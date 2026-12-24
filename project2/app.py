"""Local WPS-compatible Markdown deliverable demo."""

import os
import sqlite3
import uuid
from pathlib import Path

import streamlit as st

from benefits.agent import BenefitsAgent
from benefits.common import ROOT, config
from benefits.index_registry import read_index_pointer
from benefits.model import TRUNCATED, TRUNCATED_HINT, BudgetExceeded
from benefits.observability import Observability
from benefits.retrieval import Retriever
from benefits.store import render_answer

ACTOR = "local-demo"
PHOENIX = "http://127.0.0.1:6006"
TOOLS = {"search_benefits": "检索条款", "calculate_scenario_cost": "演算费用",
         "submit_answer": "校验答复", "save_case": "保存任务", "export_report": "导出报告"}


def reset_task():
    st.session_state.thread = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.report = None
    st.session_state.case = None
    st.session_state.read_only = False


def open_task(agent, item):
    case = agent.store.load(ACTOR, item["case_id"])
    if case["revision"] != item["revision"]:
        raise PermissionError("任务已更新")
    payload = case["payload"]
    try:
        state = agent.resume(ACTOR, item)
    except PermissionError:
        state = None
    reset_task()
    st.session_state.case = {**item, "scope": payload.get("task_scope")}
    st.session_state.read_only = state is None
    if state:
        st.session_state.messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in state["messages"] if msg["role"] in ("user", "assistant")
            and not msg.get("tool_calls") and msg.get("content")]
        if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
            st.session_state.messages[-1]["trace"] = state.get("trace", [])
    if not st.session_state.messages:
        st.session_state.messages = [{"role": "assistant", "content": render_answer(payload)}]
    path = agent.root / "output/reports" / f"{item['case_id']}.v{item['revision']}.md"
    if path.is_file():
        st.session_state.report = {"case_id": item["case_id"], "revision": item["revision"], "path": str(path)}


def show_trace(result):
    trace = result["trace"]
    with st.expander(f"查看依据和处理过程 · {len(trace)} 次工具调用"):
        if result.get("trace_id"):
            st.caption("Phoenix Trace ID")
            st.code(result["trace_id"], language=None)
        pages = {}
        for entry in trace:
            tool, data = entry["tool"], entry["result"]
            status = "完成" if data["ok"] else "未通过"
            if data.get("error_type") == "PermissionError":
                status = "权限不足"
            elif data.get("delivery_failed"):
                status = "执行失败"
            icon = "✓" if data["ok"] else "!"
            st.caption(f"{icon}　{TOOLS.get(tool, tool)} · {status}")
            if tool == "search_benefits":
                for hit in data.get("hits", []):
                    pages[hit["citation_id"]] = hit
        if pages:
            st.markdown("**检索到的资料** · 包含未引用的页面")
            for cid, hit in pages.items():
                st.markdown(f"[{cid} · PDF 第 {hit['pdf_pages'][0]} 页]({hit['source_url']})")
                st.text(hit["text"])


def show_report(agent, report):
    try:
        case = agent.store.load(ACTOR, report["case_id"])
        if case["revision"] != report["revision"]:
            st.warning("任务已有新版本。请从历史任务打开最新版。")
            return
        path = agent.root / "output/reports" / f"{case['case_id']}.v{case['revision']}.md"
        raw = path.read_bytes()
        body, _, sources = raw.decode("utf-8").partition("## 来源对照")
        if f"任务：{case['case_id']} · 版本：{case['revision']}" not in body.splitlines():
            st.warning("报告与所选任务或版本不符，请重新导出。")
            return
    except (OSError, ValueError, sqlite3.Error):
        st.warning("报告文件或任务暂时无法读取。请检查存储目录或重新导出当前版本。")
        return
    with st.container(border=True):
        st.markdown("#### 核对报告")
        st.caption(f"{path.name}　·　{len(raw) / 1024:.1f} KB")
        st.download_button("下载中文核对报告", raw, file_name=path.name, mime="text/markdown", type="primary")
        with st.expander("预览报告正文"):
            st.markdown(body)
        if sources:
            with st.expander("核对双语来源与页码"):
                st.text(sources.strip())


st.set_page_config(page_title="员工福利办理准备", page_icon="📋", layout="wide")
st.title("员工福利方案评估与办理准备")
st.caption("微软合成资料 · 仅供演示，不办理真实参保或赔付。请勿输入真实个人信息。")
st.sidebar.header("福利工作台")
try:
    limit = config()["budget_cny"]
    pointer = read_index_pointer()
    if pointer:
        st.sidebar.caption(f"知识库版本 · {pointer['current_index_id']}")
except (KeyError, ValueError, OSError):
    st.error("无法读取配置或索引指针。请检查 config.json 和 data/index_current.json。")
    st.stop()

if st.sidebar.toggle("仅检索本地资料", value=limit <= 0):
    st.subheader("查阅福利条款")
    st.caption("查看知识库命中片段和对应原文，不调用在线模型，不生成保障结论。")
    if not pointer:
        st.error("找不到索引，请按照 README.md 安装快照。")
        st.stop()
    with st.form("search"):
        query = st.text_input("检索内容", placeholder="例如：网络内门诊的自付费用")
        plans = {"全部资料": None, "Plus": "plus", "Standard": "standard", "公共资料": "shared", "Perks": "perks"}
        plan = st.selectbox("限定资料范围", list(plans))
        search = st.form_submit_button("检索条款", type="primary")
    if search and query.strip():
        try:
            if "retriever" not in st.session_state:
                st.session_state.retriever = Retriever()
            hits = st.session_state.retriever.search(query, plans[plan])
        except (ValueError, OSError, RuntimeError, KeyError, EOFError):
            st.error("无法读取本地模型或索引。请核对 README.md 中的模型和索引路径。")
            st.stop()
        if not hits:
            st.info("当前范围没有返回匹配片段，可调整关键词或资料范围。")
        for hit in hits:
            st.markdown(f"**{hit['rank']} · {hit['segment_id']}**　[来源文件]({hit['source_url']})")
            st.text(hit["text"])
            with st.expander("核对本页中英文原文"):
                st.text(hit["chinese"])
                st.text(hit["english"])
    st.stop()

if limit <= 0:
    st.info("付费问答已关闭。可使用侧栏的本地检索，或按 README.md 配置凭据和预算。")
    st.stop()

if "agent" not in st.session_state:
    try:
        observer = Observability(mode="local" if os.getenv("BENEFITS_PHOENIX") == "1" else "off",
                                 endpoint=PHOENIX, project_name="benefits-demo",
                                 event_path=ROOT / "output/demo/events.jsonl")
        st.session_state.agent = BenefitsAgent(observability=observer)
    except (ValueError, RuntimeError, OSError, sqlite3.Error, KeyError, EOFError):
        st.error("问答初始化失败。请检查凭据、本地模型、索引和目录写入权限。也可以切换至本地检索。")
        st.stop()
    reset_task()

agent = st.session_state.agent
if st.sidebar.button("新建任务", type="primary", width="stretch"):
    reset_task()

st.sidebar.subheader("历史任务")
try:
    history = agent.store.history(ACTOR)
    if history:
        choice = st.sidebar.selectbox("选择已保存任务", history, format_func=lambda row:
                                     f"{row['title'][:22]} · {row['case_id'][-6:]} v{row['revision']}")
        if st.sidebar.button("打开任务", width="stretch"):
            open_task(agent, choice)
    else:
        st.sidebar.caption("保存后可在这里重新打开。")
except (sqlite3.Error, OSError, ValueError):
    st.sidebar.error("暂时无法打开任务，请刷新列表并核对版本。")

st.sidebar.caption("本机演示身份 local-demo · 仅供单人使用")
observer = agent.observability
if observer.tracer:
    st.sidebar.link_button("打开 Phoenix · benefits-demo", PHOENIX)
elif observer.phoenix_error:
    st.sidebar.warning("Phoenix 连接失败，仅保留本地事件。")
else:
    st.sidebar.caption("运行记录 · 本地")
if observer.event_error:
    st.sidebar.warning("本地事件写入失败，请检查 output 目录。")

budget = agent.budget_summary()
if budget.get("unavailable"):
    st.sidebar.warning(budget["unavailable"])
elif "estimated_cny" in budget:
    st.sidebar.metric("累计估算费用", f"¥ {budget['estimated_cny']:.2f}")
    st.sidebar.caption(f"上限 ¥ {limit:g} · 未结预留 {budget['unsettled']} 笔")
    if budget["estimated_cny"] >= limit:
        st.warning("本机累计预算已用尽，新的付费请求将被拦截。可以切换至本地检索。")

case = st.session_state.case
if case:
    label = "待核实" if case.get("status") == "needs_review" else "已保存"
    with st.container(border=True):
        st.caption(f"{case['case_id']}　·　版本 {case['revision']}　·　{label}")
        st.subheader(case.get("title") or "已保存任务")
        if scope := case.get("scope"):
            plans = [name.title() for name in scope.get("plans", []) if name in ("plus", "standard")]
            st.caption("　·　".join([*plans, *scope.get("conditions", [])]))
    if st.session_state.read_only:
        st.info("该任务已另存或缺少原会话，仅展示保存内容。请新建任务继续咨询。")
elif not st.session_state.messages:
    st.subheader("今天想核对什么？")
    examples = [("比较方案", "仅我本人，请比较 Plus 和 Standard 的网内免赔额，保存并导出报告。"),
                ("演算费用", "假设免赔额已满足，请按允许金额 100 美元、个人比例 20% 演算并导出示例报告。"),
                ("核实未知项", "请查两方案的个人月保费。资料未说明时保留未知，保存并导出待核报告。")]
    for col, (title, sample) in zip(st.columns(3), examples):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(sample)
            if st.button("填入问题", key=title):
                st.session_state.question = sample
    st.caption("发送后可能产生模型调用费用。可在侧栏切换至本地检索。")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
            continue
        content = message["content"]
        if message["role"] == "assistant":
            content = content.replace(str(agent.root / "output/reports") + os.sep, "")
        st.markdown(content)
        if message.get("trace") or message.get("trace_id"):
            show_trace(message)

if question := st.chat_input("输入问题或补充条件，例如改为家庭参保并更新原任务", key="question",
                             disabled=st.session_state.read_only):
    st.session_state.report = None
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.spinner("正在核对资料并处理任务…"):
        reply = {"role": "assistant"}
        try:
            result = agent.chat(question, actor=ACTOR, thread_id=st.session_state.thread, resume=case)
        except BudgetExceeded:
            reply["error"] = "剩余预算不足以预留本次调用。可切换至本地检索，或检查累计费用和未结预留。"
        except PermissionError:
            reply["error"] = "无法继续该任务。请重新打开本人当前版本。"
        except (OSError, sqlite3.Error):
            reply["error"] = "本地读写失败，请检查存储目录和当前任务状态。"
        except (ValueError, RuntimeError) as exc:
            reply["error"] = TRUNCATED_HINT if str(exc) == TRUNCATED else "本轮未完成。请核对输入、模型服务及预算记录。"
        else:
            reply.update(content=result["reply"], trace=result["trace"], trace_id=result["trace_id"])
            if result["case"]:
                title = (result["answer"].get("requirements") or [question])[0]
                st.session_state.case = {**result["case"], "title": title, "scope": result["task_scope"]}
            st.session_state.report = result["report"]
            if result["trace"] and result["trace"][-1]["tool"] == "export_report" and not result["report"]:
                failure = result["trace"][-1]["result"]
                if failure.get("error_type") == "PermissionError":
                    reply["content"] += "\n\n请核对任务编号和访问权限。"
                elif failure.get("error") == "Case changed; export the current revision":
                    reply["content"] += "\n\n任务版本已变化，请重新选择当前版本。"
                elif failure.get("delivery_failed"):
                    reply["content"] += "\n\n请检查报告目录写入权限。"
        st.session_state.messages.append(reply)
    st.rerun()

if st.session_state.report:
    show_report(agent, st.session_state.report)
