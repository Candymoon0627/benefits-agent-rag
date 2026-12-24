"""DeepSeek calls with persistent conservative budget reservations."""

import json
import sqlite3
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

from benefits.common import ROOT, config, digest

TRUNCATED = "Model response truncated"
TRUNCATED_HINT = "模型输出达到长度上限，本轮未保存或导出。请缩小问题范围后重试。"


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, path, settings):
        self.settings = settings
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, kind TEXT, model TEXT, status TEXT, cost REAL, input_tokens INTEGER, output_tokens INTEGER, request_hash TEXT, created REAL)")
        self.db.commit()

    def reserve(self, kind, model, request, max_output):
        # UTF-8 byte count deliberately overestimates tokens; peak/cache-miss rates.
        input_bound = len(json.dumps(request, ensure_ascii=False).encode()) + 2000
        cost = self.cost(input_bound, max_output)
        identifier = uuid.uuid4().hex
        self.db.execute("BEGIN IMMEDIATE")
        try:
            total = self.db.execute("SELECT coalesce(sum(cost), 0) FROM calls").fetchone()[0]
            if total + cost > self.settings["budget_cny"]:
                raise BudgetExceeded(f"Estimated budget would exceed CNY {self.settings['budget_cny']}")
            self.db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?)", (identifier, kind, model, "reserved", cost, None, None, digest(request), time.time()))
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return identifier

    def cost(self, input_tokens, output_tokens):
        return (input_tokens * self.settings["input_usd_per_million"] + output_tokens * self.settings["output_usd_per_million"]) * self.settings["usd_cny"] / 1_000_000

    def settle(self, identifier, input_tokens, output_tokens):
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)) or not input_tokens:
            raise RuntimeError("Invalid model usage; reservation retained")
        cost = self.cost(input_tokens, output_tokens)
        with self.db:
            self.db.execute("UPDATE calls SET status='completed',cost=?,input_tokens=?,output_tokens=? WHERE id=? AND status='reserved'", (cost, input_tokens, output_tokens, identifier))

    def reject(self, identifier):
        with self.db:
            self.db.execute("UPDATE calls SET status='rejected',cost=0 WHERE id=? AND status='reserved'", (identifier,))

    def summary(self):
        return {"estimated_cny": round(self.db.execute("SELECT coalesce(sum(cost),0) FROM calls").fetchone()[0], 6),
                "limit_cny": self.settings["budget_cny"],
                "calls": self.db.execute("SELECT count(*) FROM calls").fetchone()[0],
                "unsettled": self.db.execute("SELECT count(*) FROM calls WHERE status='reserved'").fetchone()[0]}


class Model:
    def __init__(self):
        from dotenv import dotenv_values
        from openai import OpenAI

        self.settings = config()
        if self.settings["model"] != "deepseek-flash":
            raise ValueError("Model pricing must be reviewed before using a different model")
        values = dotenv_values((ROOT / self.settings["credentials_file"]).resolve())
        key = values.get("OPENAI_API_KEY")
        base = values.get("OPENAI_BASE_URL") or "https://api.deepseek.com"
        if not key or urlparse(base).scheme != "https" or urlparse(base).hostname != "api.deepseek.com":
            raise ValueError("A valid authorized DeepSeek configuration is required")
        self.client = OpenAI(api_key=key, base_url=base, max_retries=0, timeout=90)
        self.budget = Budget(ROOT / "output/budget.sqlite", self.settings)

    def call(self, messages, *, kind, max_tokens=3000, tools=None, json_output=False, require_tool=False):
        self.last_usage = None
        request = {"model": self.settings["model"], "messages": messages, "max_tokens": max_tokens,
                   "temperature": 0, "extra_body": {"thinking": {"type": "disabled"}}}
        if tools:
            request["tools"] = tools
            if require_tool:
                request["tool_choice"] = "required"
        if json_output:
            request["response_format"] = {"type": "json_object"}
        identifier = self.budget.reserve(kind, self.settings["model"], request, max_tokens)
        try:
            response = self.client.chat.completions.create(**request)
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            if status and 400 <= status < 500 and status != 408:
                self.budget.reject(identifier)
            # Uncertain network failures retain their reservation. Never retry silently.
            raise RuntimeError(f"Model call failed ({type(exc).__name__}, HTTP {status}); budget reservation recorded") from None
        if getattr(response, "usage", None) is None:
            raise RuntimeError("Missing model usage; reservation retained")
        self.budget.settle(identifier, getattr(response.usage, "prompt_tokens", None),
                           getattr(response.usage, "completion_tokens", None))
        self.last_usage = (response.usage.prompt_tokens, response.usage.completion_tokens)
        if not getattr(response, "choices", None) or not getattr(response.choices[0], "message", None):
            raise RuntimeError("Empty model response")
        if response.choices[0].finish_reason == "length":
            raise RuntimeError(TRUNCATED)
        return response.choices[0].message
