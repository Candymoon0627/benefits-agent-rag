"""Actor-scoped, versioned task persistence and real Markdown report exports."""

import json
import sqlite3
import uuid
from pathlib import Path


def finding_citations(finding):
    if "evidence" in finding:
        return list(dict.fromkeys(ref["citation_id"] for ref in finding["evidence"]))
    return finding.get("citation_ids", [])


def render_answer(payload, *, report=False):
    """Use the same findings and citations for chat and exported cases, including old revisions."""
    lines = []
    plans = {"plus": "Plus", "standard": "Standard", "shared": "通用资料", "perks": "PerksPlus"}
    for finding in payload.get("findings", []):
        references = " ".join(f"[{cid}]" for cid in finding_citations(finding))
        label = {"supported": "依据", "conflict": "原文冲突", "unknown": "待核实"}.get(finding["status"], finding["status"])
        if finding.get("topic"):
            title = f"{plans[finding['plan_id']]} · {finding['topic']}"
            label = title if finding["status"] == "supported" else f"{title} · {label}"
        claim = finding["claim"]
        if report and finding["status"] != "conflict":
            # The report prints each bound price with its own source below.
            prices = [ref["statement"] for ref in finding.get("evidence", [])
                      if ref.get("amount_ids") and ref.get("statement")]
            if prices:
                claim = claim.removesuffix("\n  - 费用 · " + "。".join(prices) + "。")
        lines.append(f"- **{label}** {claim} {references}".rstrip())
        if finding.get("conditions"):
            lines.append(f"  - 适用条件 · {'、'.join(finding['conditions'])}")
        for ref in finding.get("evidence", []):
            if not ref.get("statement") or not (report or finding["status"] == "conflict"):
                continue
            kind = {"rule": "规定", "example": "示例", "exception": "例外", "exclusion": "除外",
                    "limitation": "限制", "other": "说明"}[ref["evidence_type"]]
            lines.append(f"  - {kind} · {ref['statement']} [{ref['citation_id']}]")
    if report or payload.get("calculations"):
        lines.extend(["", "## 示例计算", ""])
    for calculation in payload.get("calculations", []):
        if calculation.get("rule_id") == "arithmetic":
            lines.extend(f"- {formula}" for formula in calculation["formulas"])
            pages = " ".join(f"[{cid}]" for cid in calculation["sources"])
            lines.append(f"- 按本轮输入演示，每步四舍五入到美分，实际给付需另行核实。{pages}")
            continue
        lines.extend([f"- {calculation['formula']}；保险方示例余额：{calculation['insurer_remainder']} USD。",
                      f"- 前提：仅作示例、免赔额已满足；舍入：{calculation['rounding']}。[{calculation['citation_id']}]",
                      f"- {calculation['limitation']}"])
    if report and not payload.get("calculations"):
        lines.append("未进行计算；没有足够假设时不推算费用。")
    if payload.get("unresolved"):
        lines.extend(["", "## 待补充与待核实", "", *[f"- {x}" for x in payload.get("unresolved", [])]])
    if payload.get("preparation"):
        lines.extend(["", "## 办理准备草稿", ""])
    for item in payload.get("preparation", []):
        if isinstance(item, str):
            lines.append(f"- {item}")
        else:
            label = "原文依据" if item["basis"] == "source" else "建议核对"
            references = " ".join(f"[{cid}]" for cid in item["citation_ids"])
            lines.append(f"- **{label}**：{item['item']} {references}")
    if payload.get("next_steps"):
        lines.extend(["", "## 下一步", "", *[f"- {x}" for x in payload.get("next_steps", [])]])
    return "\n".join(lines).strip()


class CaseStore:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, actor TEXT NOT NULL, request_id TEXT NOT NULL, revision INTEGER NOT NULL, payload TEXT NOT NULL, UNIQUE(actor, request_id))")
        self.db.execute("CREATE TABLE IF NOT EXISTS active_cases (actor TEXT NOT NULL, thread TEXT NOT NULL, request_id TEXT NOT NULL, PRIMARY KEY(actor, thread))")
        self.db.commit()

    def _active_request(self, actor, thread):
        # Existing sessions used the thread key itself for their first case.
        row = self.db.execute("SELECT request_id FROM active_cases WHERE actor=? AND thread=?", (actor, thread)).fetchone()
        return row[0] if row else thread

    def save(self, actor, request_id, payload, *, expected=None, create=False):
        if not actor or not request_id:
            raise ValueError("actor and request_id required")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self.db:
            thread = request_id
            request_id = uuid.uuid4().hex if create else self._active_request(actor, thread)
            current = self.db.execute("SELECT id, revision, payload FROM cases WHERE actor=? AND request_id=?", (actor, request_id)).fetchone()
            if expected and (not current or current[:2] != (expected["case_id"], expected["revision"])):
                raise PermissionError("原任务已变更，请确认后再更新")
            if current:
                identifier, revision, old = current
                if old != encoded:
                    revision += 1
                    changed = self.db.execute("UPDATE cases SET revision=?,payload=? WHERE id=? AND revision=?",
                                              (revision, encoded, identifier, current[1]))
                    if not changed.rowcount:
                        raise PermissionError("原任务已变更，请确认后再更新")
            else:
                identifier, revision = "BEN-" + uuid.uuid4().hex[:12], 1
                self.db.execute("INSERT INTO cases VALUES (?,?,?,?,?)", (identifier, actor, request_id, revision, encoded))
                if create:
                    self.db.execute("INSERT OR REPLACE INTO active_cases VALUES (?,?,?)", (actor, thread, request_id))
        return {"case_id": identifier, "revision": revision, "status": payload.get("status", "needs_review")}

    def current(self, actor, request_id):
        request_id = self._active_request(actor, request_id)
        row = self.db.execute("SELECT id,revision FROM cases WHERE actor=? AND request_id=?", (actor, request_id)).fetchone()
        return {"case_id": row[0], "revision": row[1]} if row else None

    def history(self, actor):
        rows = self.db.execute(
            "SELECT id, revision, json_extract(payload, '$.requirements[0]'), json_extract(payload, '$.status') "
            "FROM cases WHERE actor=? ORDER BY rowid DESC", (actor,))
        return [{"case_id": identifier, "revision": revision, "title": title or identifier, "status": status}
                for identifier, revision, title, status in rows]

    def resume_thread(self, actor, identifier, revision):
        row = self.db.execute(
            "SELECT coalesce(a.thread, c.request_id) FROM cases c LEFT JOIN active_cases a "
            "ON a.actor=c.actor AND a.request_id=c.request_id WHERE c.actor=? AND c.id=? AND c.revision=?",
            (actor, identifier, revision)).fetchone()
        if not row or self.current(actor, row[0]) != {"case_id": identifier, "revision": revision}:
            raise PermissionError("任务或版本已变更，请重新选择当前任务。")
        return row[0]

    def load(self, actor, identifier):
        row = self.db.execute("SELECT revision,payload FROM cases WHERE id=? AND actor=?", (identifier, actor)).fetchone()
        if row is None:
            raise PermissionError("Case not found or not owned by actor")
        return {"case_id": identifier, "revision": row[0], "payload": json.loads(row[1])}

    def export(self, actor, identifier, revision, output_dir, evidence):
        case = self.load(actor, identifier)
        if revision != case["revision"]:
            raise ValueError("Case changed; export the current revision")
        payload = case["payload"]
        cited = sorted({cid for finding in payload.get("findings", []) for cid in finding_citations(finding)})
        for calculation in payload.get("calculations", []):
            pages = calculation["sources"] if calculation.get("rule_id") == "arithmetic" else [calculation["citation_id"]]
            cited = sorted(set(cited) | set(pages))
        cited = sorted(set(cited) | set(payload.get("review_citations", [])))
        cited = sorted(set(cited) | {cid for item in payload.get("preparation", []) if isinstance(item, dict) for cid in item.get("citation_ids", [])})
        if any(cid not in evidence for cid in cited):
            raise ValueError("Report contains unknown citation IDs")
        scope = payload.get("knowledge_scope", "index manifest scope")
        index_id = payload.get("index_id", "unknown")
        lines = ["# 福利方案核对报告", "", f"任务：{identifier} · 版本：{revision}", "",
                 f"> 微软合成福利资料演示；知识库范围：{scope}；索引：{index_id}。不是实际保险建议、审批或参保结果。", "",
                 "## 需求", "", *[f"- {x}" for x in payload.get("requirements", [])], ""]
        if payload.get("findings"):
            lines.extend(["## 核对结果", ""])
        lines.extend([render_answer(payload, report=True), "", "## 来源对照", ""])
        for cid in cited:
            chunk = evidence[cid]
            lines.extend([f"### {cid}", "", f"原文件：{chunk['source_file']}；PDF物理页：{chunk['pdf_pages']}；SHA-256：{chunk['source_sha256']}", "",
                          f"固定版本来源：{chunk['source_url']}", "", "中文：", "", chunk.get("chinese", chunk.get("text", "")),
                          "", "英文原文：", "", chunk["english"], ""])
        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{identifier}.v{revision}.md"
        temporary = path.with_suffix(".md.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)
        return {"ok": True, "path": str(path.resolve()), "case_id": identifier, "revision": revision, "citations": len(cited)}
