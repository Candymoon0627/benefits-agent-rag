"""Single-user, loopback-only Assistant UI host. The agent owns all task state."""

import os
import sqlite3
from contextlib import asynccontextmanager
from threading import Lock
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from benefits.agent import BenefitsAgent
from benefits.common import ROOT, config, digest
from benefits.index_registry import read_index_pointer
from benefits.model import TRUNCATED, TRUNCATED_HINT, BudgetExceeded
from benefits.observability import Observability
from benefits.retrieval import Retriever
from benefits.store import render_answer


ACTOR = "local-demo"
PHOENIX = "http://127.0.0.1:6006"
CaseId = Annotated[str, Field(pattern=r"^BEN-[0-9a-f]{12}$")]
Revision = Annotated[int, Field(gt=0)]


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: CaseId
    revision: Revision


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=16000)
    thread: UUID
    resume: Case | None = None


class Lookup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=2000)
    plan: Literal["plus", "standard", "shared", "perks"] | None = None


@asynccontextmanager
async def lifespan(app):
    app.state.agent = app.state.retriever = None
    app.state.error = None
    try:
        if config()["budget_cny"] > 0:
            observer = Observability(mode="local" if os.getenv("BENEFITS_PHOENIX") == "1" else "off",
                                     endpoint=PHOENIX, project_name="benefits-demo",
                                     event_path=ROOT / "output/demo/events.jsonl")
            app.state.agent = BenefitsAgent(observability=observer)
            app.state.retriever = app.state.agent.retriever
    except (KeyError, ValueError, OSError, RuntimeError, EOFError, sqlite3.Error):
        app.state.error = "问答初始化失败，请检查配置、凭据、本地模型、索引及写入权限。仍可尝试本地检索。"
    try:
        yield
    finally:
        if app.state.agent:
            app.state.agent.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
busy = Lock()


@app.middleware("http")
async def local_access(request: Request, call_next):
    # No cross-site form submissions or framing of a billable local action.
    origin = str(request.base_url).rstrip("/")
    if request.method == "POST" and (request.headers.get("x-benefits-ui") != "1" or
                                     request.headers.get("origin", origin) != origin):
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def active_agent():
    if not app.state.agent:
        raise HTTPException(503, app.state.error or "在线问答已关闭，可使用本地检索。")
    return app.state.agent


@app.get("/api/workspace")
def workspace():
    agent = app.state.agent
    try:
        index_id = getattr(app.state.retriever, "index_id", None) or (read_index_pointer() or {}).get("current_index_id")
        observer = agent and agent.observability
        return {"online": bool(agent), "error": app.state.error, "index": index_id,
                "tasks": agent.store.history(ACTOR) if agent else [],
                "budget": agent.budget_summary() if agent else None,
                "phoenix": PHOENIX if observer and observer.tracer else None,
                "phoenix_error": bool(observer and observer.phoenix_error),
                "event_error": bool(observer and observer.event_error)}
    except (OSError, ValueError, sqlite3.Error):
        raise HTTPException(503, "无法读取任务或索引，请检查本地存储。")


def load_case(identifier, revision):
    try:
        case = active_agent().store.load(ACTOR, identifier)
    except PermissionError:
        raise HTTPException(404, "无法访问此任务。")
    except (sqlite3.Error, ValueError):
        raise HTTPException(503, "暂时无法读取任务。")
    if case["revision"] != revision:
        raise HTTPException(409, "任务版本已更新，请重新打开最新任务。")
    return case["payload"]


def report_path(agent, identifier, revision):
    return agent.root / "output/reports" / f"{identifier}.v{revision}.md"


@app.get("/api/tasks/{identifier}/{revision}/report")
def report(identifier: CaseId, revision: Revision):
    load_case(identifier, revision)
    path = report_path(active_agent(), identifier, revision)
    try:
        raw = path.read_bytes()
        body = raw.decode("utf-8").partition("## 来源对照")[0]
    except (OSError, UnicodeError):
        raise HTTPException(404, "报告文件不可用，请重新导出。")
    if f"任务：{identifier} · 版本：{revision}" not in body.splitlines():
        raise HTTPException(409, "报告与任务版本不符，请重新导出。")
    return Response(raw, media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{path.name}"'})


def message(agent, role, text, trace=(), trace_id=None):
    # Only display user-visible turns, tool outcomes and supporting excerpts.
    pages, steps = {}, []
    for entry in trace:
        result = entry["result"]
        steps.append({"tool": entry["tool"], "ok": result["ok"],
                      "denied": result.get("error_type") == "PermissionError",
                      "failed": bool(result.get("delivery_failed"))})
        if entry["tool"] == "search_benefits":
            for hit in result.get("hits", []):
                pages[hit["citation_id"]] = {k: hit[k] for k in ("citation_id", "pdf_pages", "source_url", "text")}
    if role == "assistant":
        text = text.replace(str(agent.root / "output/reports") + os.sep, "")
    return {"role": role, "content": text, "steps": steps, "pages": list(pages.values()), "traceId": trace_id}


@app.get("/api/tasks/{identifier}/{revision}")
def open_task(identifier: CaseId, revision: Revision):
    agent = active_agent()
    payload = load_case(identifier, revision)
    try:
        state = agent.resume(ACTOR, {"case_id": identifier, "revision": revision})
    except PermissionError:
        state = None
    except (OSError, ValueError, sqlite3.Error):
        raise HTTPException(503, "无法恢复原会话，请检查本地存储。")
    turns = [m for m in state["messages"] if m["role"] in ("user", "assistant")
             and not m.get("tool_calls") and m.get("content")] if state else []
    messages = [message(agent, m["role"], m["content"], state.get("trace", []) if m is turns[-1]
                        and m["role"] == "assistant" else []) for m in turns]
    return {"messages": messages or [message(agent, "assistant", render_answer(payload))],
            "readOnly": state is None, "scope": payload.get("task_scope"),
            "report": report_path(agent, identifier, revision).is_file()}


@app.post("/api/chat")
def chat(body: Question):
    agent = active_agent()
    if not body.text.strip():
        raise HTTPException(422, "请输入问题。")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "本机正在处理另一项请求，请等待完成。")
    try:
        thread = body.thread.hex
        resume = body.resume.model_dump() if body.resume else None
        if not resume and agent.store.current(ACTOR, digest({"actor": ACTOR, "thread": thread})):
            raise HTTPException(409, "该会话已有任务，请打开最新版本继续。")
        result = agent.chat(body.text, actor=ACTOR, thread_id=thread, resume=resume)
    except BudgetExceeded:
        raise HTTPException(402, "预算不足以预留本次调用，请核对累计费用或使用本地检索。")
    except PermissionError:
        raise HTTPException(409, "无法继续该任务，请重新打开本人当前版本。")
    except (OSError, sqlite3.Error):
        raise HTTPException(503, "本地读写失败，请核对任务状态和报告目录。")
    except (ValueError, RuntimeError) as exc:
        if str(exc) == TRUNCATED:
            raise HTTPException(502, TRUNCATED_HINT)
        raise HTTPException(502, "本轮未完成，请核对模型服务、输入和预算记录。")
    finally:
        busy.release()
    report = result["report"]
    return {"message": message(agent, "assistant", result["reply"], result["trace"], result["trace_id"]),
            "task": result["case"], "scope": result["task_scope"],
            "report": {k: report[k] for k in ("case_id", "revision")} if report else None}


@app.post("/api/search")
def search(body: Lookup):
    if not body.query.strip():
        raise HTTPException(422, "请输入检索内容。")
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "本机正在处理另一项请求，请等待完成。")
    try:
        if not app.state.retriever:
            app.state.retriever = Retriever()
        hits = app.state.retriever.search(body.query, body.plan)
        return [{k: hit[k] for k in ("segment_id", "pdf_pages", "source_url", "text", "chinese", "english")}
                for hit in hits]
    except (ValueError, KeyError, RuntimeError, OSError, EOFError):
        raise HTTPException(503, "无法读取本地资料，请检查模型及索引。")
    finally:
        busy.release()


app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True, check_dir=False))
