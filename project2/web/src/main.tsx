import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity, BookOpenText, ChevronDown, CircleAlert, Database, FileText, MessageSquareText,
  PanelLeft, Plus, RefreshCw, ShieldCheck, Wallet, X,
} from "lucide-react";
import { api, errorText, taskUrl, type Opened, type Ref, type Reply, type Scope, type Task, type Turn, type Workspace } from "./api";
import { Conversation } from "./thread";
import { Lookup, Panel, Report, Trace } from "./panels";
import "./style.css";

const mobile = () => window.matchMedia("(max-width: 760px)").matches;

function Assistant() {
  const [workspace, setWorkspace] = useState<Workspace>();
  const [error, setError] = useState("");
  const [nav, setNav] = useState(() => !mobile());
  const [panel, setPanel] = useState<"lookup" | "report" | Turn>();
  const [thread, setThread] = useState(() => crypto.randomUUID());
  const [turns, setTurns] = useState<Turn[]>([]);
  const [task, setTask] = useState<Ref>();
  const [scope, setScope] = useState<Scope>();
  const [report, setReport] = useState<Ref>();
  const [readOnly, setReadOnly] = useState(false);
  const [working, setWorking] = useState<"open" | "send">();
  const sending = useRef(false);
  const active = workspace?.tasks.find(t => t.case_id === task?.case_id);
  const budget = workspace?.budget;
  const stale = task && active && task.revision !== active.revision;
  const blocked = readOnly || stale ? "任务已变更或无法恢复，仅供查看。请打开最新任务或新建对话。" :
    !workspace ? error || "正在连接本机服务…" :
    !workspace.online ? workspace.error || "在线问答已关闭，可使用本地检索。" :
    budget && budget.estimated_cny >= budget.limit_cny ? "累计预算已用尽，可使用本地检索。" : undefined;

  async function refresh() {
    try {
      setWorkspace(await api<Workspace>("/api/workspace"));
      setError("");
    } catch (e) { setError(errorText(e)); }
  }
  useEffect(() => { void refresh(); }, []);

  function select(item?: Task, data?: Opened) {
    setThread(crypto.randomUUID());
    setTurns(data?.messages ?? []);
    setTask(item && { case_id: item.case_id, revision: item.revision });
    setScope(data?.scope);
    setReport(data?.report ? item : undefined);
    setReadOnly(!!data?.readOnly);
    setPanel(undefined);
    setError("");
    if (mobile()) setNav(false);
  }

  async function open(item: Task) {
    setWorking("open");
    try { select(item, await api<Opened>(taskUrl(item))); }
    catch (e) { await refresh(); setError(errorText(e)); }
    finally { setWorking(undefined); }
  }

  async function send(text: string) {
    if (sending.current || working || blocked) return;
    sending.current = true;
    setWorking("send");
    setReport(undefined);
    setTurns(prev => [...prev, { role: "user", content: text }]);
    try {
      const reply = await api<Reply>("/api/chat", { thread, text, resume: task });
      setTurns(prev => [...prev, reply.message]);
      if (reply.task) {
        setTask({ case_id: reply.task.case_id, revision: reply.task.revision });
        setScope(reply.scope);
      }
      setReport(reply.report);
    } catch (e) {
      setTurns(prev => [...prev, { role: "assistant", content: errorText(e), error: true }]);
    } finally {
      await refresh();
      setWorking(undefined);
      sending.current = false;
    }
  }

  const local = () => setPanel("lookup");
  return <div className={"app" + (nav ? " nav-open" : "")} onKeyDown={e => {
    if (e.key === "Escape" && !panel && mobile()) setNav(false);
  }}>
    {nav && <button className="scrim" aria-label="收起导航" onClick={() => setNav(false)} />}
    <aside>
      <div className="brand"><img src="/leaf.svg" alt="" />福利助手
        <button className="icon mobile" aria-label="关闭菜单" onClick={() => setNav(false)}><X size={18} /></button>
      </div>
      <button className="new" disabled={!!working} onClick={() => select()}><Plus size={18} />新建对话</button>
      <button className="nav-item" disabled={!!working} onClick={local}><BookOpenText size={17} />本地检索</button>
      <div className="history-label">已保存任务
        <button className="icon" disabled={!!working} title="刷新任务" aria-label="刷新任务" onClick={refresh}><RefreshCw size={14} /></button>
      </div>
      <nav>{workspace?.tasks.map(item =>
        <button disabled={!!working} className="nav-item" key={item.case_id} title={item.title + " · " + item.case_id}
          aria-current={item.case_id === task?.case_id} onClick={() => open(item)}>
          <MessageSquareText size={15} /><span>{item.title}</span><small>{item.case_id.slice(-4)} · v{item.revision}</small>
        </button>)}
        {workspace && !workspace.tasks.length && <p className="hint">对话中要求保存任务后，可在这里继续。</p>}
      </nav>
      <div className="side-bottom">
        {workspace?.phoenix && <a className="nav-item" href={workspace.phoenix} target="_blank" rel="noreferrer"><Activity size={16} />Phoenix 追踪</a>}
        <details className="info">
          <summary><Wallet size={16} />{budget && !budget.unavailable ? "累计费用 · ¥" + budget.estimated_cny.toFixed(2) : "本机信息"}<ChevronDown size={14} /></summary>
          <div>
            {budget && (budget.unavailable || <p>估算上限 ¥{budget.limit_cny} · 未结预留 {budget.unsettled} 笔</p>)}
            <p>本机演示身份 · local-demo</p>
            <p>索引 · {workspace?.index || "未就绪"}</p>
            <p>{workspace?.phoenix ? "Phoenix · benefits-demo" : "运行记录 · 本地"}</p>
          </div>
        </details>
      </div>
    </aside>
    <main>
      <header>
        <button className="icon" aria-label="切换侧栏" onClick={() => setNav(!nav)}><PanelLeft size={19} /></button>
        <span className="divider" />
        <strong title={active?.title}>{working === "open" ? "正在打开…" : active?.title || (turns.length ? "当前对话" : "新对话")}</strong>
        {task && <span className="badge">v{task.revision}</span>}
        <div className="head-end">
          {report && !stale ? <button className="primary" onClick={() => setPanel("report")}><FileText size={16} />查看报告</button> :
            <button className="library" onClick={local} disabled={!!working} title={workspace?.index}>
              <Database size={15} />福利知识库
            </button>}
        </div>
      </header>
      {task && <div className="scope">
        <span>{task.case_id}</span><span>{stale ? "已更新" : active?.status === "needs_review" ? "待核实" : "已保存"}</span>
        {scope && <span>{[...scope.plans.map(p => p[0]?.toUpperCase() + p.slice(1)), ...scope.conditions].join(" · ")}</span>}
      </div>}
      {(error || workspace?.phoenix_error || workspace?.event_error) && <div className="banner" role="alert">
        <CircleAlert size={15} />{error || (workspace?.event_error ? "本地事件写入失败，请检查目录。" : "Phoenix 未连接，仅保留本地事件。")}
        {error && <button onClick={refresh}>刷新</button>}
      </div>}
      <Conversation key={thread} turns={turns} blocked={working === "open" ? "正在打开任务…" : blocked} send={send} busy={working === "send"}
        local={local} inspect={setPanel} />
      <footer><ShieldCheck size={14} />微软合成资料 · 仅供演示，请勿输入个人隐私。{workspace?.online && "发送问题会产生模型费用。"}</footer>
    </main>
    {panel && <Panel title={panel === "lookup" ? "本地检索" : panel === "report" ? "核对报告" : "依据与处理过程"} close={() => setPanel(undefined)}>
      {panel === "lookup" ? <Lookup /> : panel === "report" ? report && <Report target={report} /> : <Trace turn={panel} />}
    </Panel>}
  </div>;
}

createRoot(document.getElementById("root")!).render(<Assistant />);
