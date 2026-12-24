import { useEffect, useRef, useState, type ReactNode } from "react";
import { Check, CircleAlert, Download, ExternalLink, Search, X } from "lucide-react";
import { api, errorText, request, taskUrl, type Hit, type Ref, type Turn, type Source } from "./api";
import { RichText } from "./thread";

export function Panel({ title, close, children }: { title: string; close: () => void; children: ReactNode }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return <dialog ref={dialog} onCancel={close} aria-label={title}
    onClick={e => { if (e.target === e.currentTarget) close(); }}>
    <div className="panel">
      <header><strong>{title}</strong><button className="icon" aria-label="关闭" onClick={close}><X size={19} /></button></header>
      <div className="panel-content">{children}</div>
    </div>
  </dialog>;
}

const tools: Record<string, string> = {
  search_benefits: "检索条款", calculate_scenario_cost: "演算费用",
  submit_answer: "校验答复", save_case: "保存任务", export_report: "导出报告",
};

function SourceCard({ entry, label }: { entry: Source; label: string }) {
  return <>
    <a href={entry.source_url} target="_blank" rel="noreferrer">{label} · PDF 第 {entry.pdf_pages.join("、")} 页 <ExternalLink size={13} /></a>
    <RichText text={entry.text} />
  </>;
}

export function Trace({ turn }: { turn: Turn }) {
  return <>
    {turn.traceId && <p className="meta">Trace ID　<code>{turn.traceId}</code></p>}
    <ol className="steps">{turn.steps?.map((step, i) =>
      <li key={i}>{step.ok ? <Check size={16} /> : <CircleAlert size={16} />}
        {tools[step.tool] ?? step.tool}
        <span>{step.ok ? "完成" : step.denied ? "权限不足" : step.failed ? "执行失败" : "未通过"}</span>
      </li>)}</ol>
    {!!turn.pages?.length && <>
      <h3>检索到的资料</h3>
      <p className="meta">包含未引用的页面，实际引用请以答复和报告为准。</p>
      {turn.pages.map(page => <article key={page.citation_id}>
        <SourceCard entry={page} label={page.citation_id} />
      </article>)}
    </>}
  </>;
}

export function Lookup() {
  const [hits, setHits] = useState<Hit[]>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  return <>
    <p className="meta">仅查询本机资料，不调用在线模型，不产生问答费用。</p>
    <form className="lookup" onSubmit={async e => {
      e.preventDefault();
      const data = new FormData(e.currentTarget);
      if (pending || !String(data.get("query")).trim()) return;
      setPending(true);
      setError("");
      setHits(undefined);
      try {
        setHits(await api<Hit[]>("/api/search", { query: data.get("query"), plan: data.get("plan") || null }));
      } catch (e) { setError(errorText(e)); }
      finally { setPending(false); }
    }}>
      <select name="plan" aria-label="限定资料范围">
        <option value="">全部资料</option><option value="plus">Plus</option>
        <option value="standard">Standard</option><option value="shared">公共资料</option><option value="perks">PerksPlus</option>
      </select>
      <input name="query" type="search" aria-label="检索内容" placeholder="如：网络内门诊" maxLength={2000} required autoFocus />
      <button className="primary" disabled={pending}><Search size={16} />检索</button>
    </form>
    {pending && <p role="status">正在查询本地知识库…</p>}
    {error && <p role="alert" className="error">{error}</p>}
    {hits && !hits.length && <p>当前范围未找到片段，请调整关键词或资料范围。</p>}
    {hits?.map(hit => <article key={hit.segment_id}>
      <SourceCard entry={hit} label={hit.segment_id} />
      <details><summary>中英文原文</summary><p className="excerpt">{hit.chinese}</p><p className="excerpt">{hit.english}</p></details>
    </article>)}
  </>;
}

export function Report({ target }: { target: Ref }) {
  const [content, setContent] = useState("");
  const [error, setError] = useState("");
  const url = taskUrl(target) + "/report";
  useEffect(() => {
    request(url).then(r => r.text()).then(setContent).catch(e => setError(errorText(e)));
  }, [url]);
  if (error) return <p role="alert" className="error">{error}</p>;
  if (!content) return <p role="status">正在核对报告版本…</p>;
  const [body, ...sources] = content.split("## 来源对照");
  return <>
    <div className="report-actions">
      <span>{target.case_id} · v{target.revision}</span>
      <button className="primary" onClick={async () => {
        try {
          const file = await request(url);
          const link = document.createElement("a");
          link.href = URL.createObjectURL(await file.blob());
          link.download = target.case_id + ".v" + target.revision + ".md";
          link.click();
          setTimeout(() => URL.revokeObjectURL(link.href), 1000);
        } catch (e) { setError(errorText(e)); }
      }}><Download size={16} />下载报告</button>
    </div>
    <RichText text={body} />
    {!!sources.length && <details><summary>双语来源与页码</summary><p className="excerpt">{sources.join("## 来源对照")}</p></details>}
  </>;
}
