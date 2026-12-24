"""Local event logging with optional Phoenix OpenTelemetry spans."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

from benefits.common import ROOT


_REGISTERED_PROJECTS: set[str] = set()
_SENSITIVE_KEYS = re.compile(r"(?:api|access|secret|password|token|authorization|phone)", re.I)
_EMAIL = re.compile(r"\b[^\s@]+@[^\s@]+\.[^\s@]+\b")
_PHONE = re.compile(r"(?<!\d)\+?\d[\d\s-]{7,}\d(?!\d)")
_CREDENTIAL = re.compile(
    r"(?i)\b(?:bearer\s+|api[_ -]?key\s*[:=]\s*|token\s*[:=]\s*|secret\s*[:=]\s*|"
    r"password\s*[:=]\s*|authorization\s*[:=]\s*)[^\s,;]+"
)
_API_TOKEN = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")


def _redact(value):
    if isinstance(value, dict):
        return {key: "[redacted]" if _SENSITIVE_KEYS.search(str(key)) else _redact(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        value = value.replace(str(ROOT), "[project]")
        value = _EMAIL.sub("[email]", value)
        value = _CREDENTIAL.sub("[redacted]", value)
        value = _API_TOKEN.sub("[redacted]", value)
        return _PHONE.sub("[phone]", value)
    return value


def _json(value):
    return json.dumps(_redact(value), ensure_ascii=False, sort_keys=True, default=str)


class _NullSpan:
    trace_id = None
    span_id = None

    def set_attribute(self, _key, _value):
        return None

    def record_exception(self, _error):
        return None

    def set_status(self, _status):
        return None


class SpanHandle:
    def __init__(self, span, event):
        self._span = span
        self._event = event
        context = getattr(span, "get_span_context", lambda: None)()
        self._trace_id = format(context.trace_id, "032x") if context and context.is_valid else None
        self._span_id = format(context.span_id, "016x") if context and context.is_valid else None

    @property
    def trace_id(self):
        return self._trace_id

    @property
    def span_id(self):
        return self._span_id

    def set_attribute(self, key, value):
        if key in ("llm.max_tokens", "llm.token_count.prompt", "llm.token_count.completion",
                   "llm.token_count.total") and type(value) is int:
            safe = value
        else:
            safe = "[redacted]" if _SENSITIVE_KEYS.search(str(key)) else _redact(value)
        self._event.setdefault("attributes", {})[key] = safe
        if isinstance(safe, (dict, list)):
            safe = _json(safe)
        elif not isinstance(safe, (str, int, float, bool)) and safe is not None:
            safe = str(safe)
        self._span.set_attribute(key, safe)

    def set_output(self, value):
        self.set_attribute("output.value", value)
        self.set_attribute("output.mime_type", "application/json" if isinstance(value, (dict, list)) else "text/plain")

    def record_exception(self, error):
        self._span.record_exception(error)


class Observability:
    """Emit durable local events and optionally mirror them to Phoenix."""

    def __init__(self, *, mode="off", project_name="benefits-agent", run_id=None, event_path=None,
                 endpoint=None):
        if mode not in {"off", "local", "required"}:
            raise ValueError("mode must be off, local, or required")
        self.mode = mode
        self.project_name = project_name
        self.run_id = run_id or uuid.uuid4().hex
        self.event_path = Path(event_path) if event_path else None
        self.tracer = None
        self.phoenix_error = None
        self.event_error = None
        if mode != "off":
            self._configure_phoenix(endpoint)

    def _configure_phoenix(self, endpoint):
        try:
            from phoenix.otel import register
            collector = endpoint or os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://127.0.0.1:6006")
            health_url = collector.rstrip("/").removesuffix("/v1/traces")
            with urllib.request.urlopen(health_url, timeout=2):
                pass
            if not collector.rstrip("/").endswith("/v1/traces"):
                collector = collector.rstrip("/") + "/v1/traces"
            if self.project_name not in _REGISTERED_PROJECTS:
                register(project_name=self.project_name, endpoint=collector, auto_instrument=False, batch=False)
                _REGISTERED_PROJECTS.add(self.project_name)
            from opentelemetry import trace
            self.tracer = trace.get_tracer(self.project_name)
        except Exception as exc:
            self.phoenix_error = f"{type(exc).__name__}: {exc}"
            if self.mode == "required":
                raise RuntimeError(f"Phoenix is required but unavailable: {self.phoenix_error}") from exc

    def _write_event(self, event):
        if self.event_path is None:
            return
        self.event_path.parent.mkdir(parents=True, exist_ok=True)
        with self.event_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    @contextmanager
    def span(self, kind, name, attributes=None):
        started = time.perf_counter()
        event = {
            "run_id": self.run_id,
            "project_name": self.project_name,
            "event_type": kind.lower(),
            "name": name,
            "started_at": time.time(),
            "attributes": {},
        }
        context = self.tracer.start_as_current_span(name) if self.tracer else nullcontext(_NullSpan())
        with context as raw_span:
            span = SpanHandle(raw_span, event)
            span.set_attribute("openinference.span.kind", {
                "AGENT": "AGENT", "LLM": "LLM", "RETRIEVER": "RETRIEVER", "TOOL": "TOOL",
                "REPORT": "CHAIN", "CHAIN": "CHAIN"
            }.get(kind.upper(), "CHAIN"))
            if attributes:
                for key, value in attributes.items():
                    span.set_attribute(key, value)
            event["trace_id"] = span.trace_id
            event["span_id"] = span.span_id
            try:
                yield span
            except Exception as exc:
                span.set_attribute("error.type", type(exc).__name__)
                span.set_output({"ok": False, "error": str(exc)})
                span.record_exception(exc)
                event["status"] = "error"
                raise
            else:
                event["status"] = "ok"
            finally:
                event["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
                try:
                    self._write_event(event)
                except OSError as exc:
                    if self.mode == "required":
                        raise
                    self.event_error = type(exc).__name__

