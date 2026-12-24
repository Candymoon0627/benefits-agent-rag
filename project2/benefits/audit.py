"""Deterministic audits for conversion, translation, and index artifacts."""

import argparse
import json
import re
from benefits.common import ROOT, digest, read_json, write_json
from benefits.index_registry import active_index_dir
from benefits.translate import quantities, validate_translation


TERM_RULES = {
    "must": ("必须", "需", "应", "务必", "须"),
    "may": ("可能", "可", "可以", "有权"),
    "usually": ("通常", "一般"),
    "only": ("仅", "只", "仅限", "只能", "只有", "供演示"),
    "not covered": ("不承保", "不覆盖", "不涵盖", "不包括", "不予报销", "不支付", "不属于承保", "不在", "不属于", "未列入", "未被覆盖", "覆盖范围之外"),
    "individual": ("个人", "单独", "员工", "成员", "该职位", "该人员", "此人"),
    "family": ("家庭", "家属", "一家", "家人", "亲友"),
    "in-network": ("网络内", "网络中", "网络内医疗机构", "网络内提供者", "定点", "参与网络", "网络中的提供者"),
}


def conversion_audit():
    artifact = read_json(ROOT / "data/converted/full/full_segments.json")
    records = artifact["records"]
    issues = []
    seen = set()
    for record in records:
        identifier = record.get("segment_id")
        if identifier in seen:
            issues.append({"segment_id": identifier, "issue": "duplicate segment_id"})
        seen.add(identifier)
        if not record.get("english", "").strip():
            issues.append({"segment_id": identifier, "issue": "empty english"})
        if not record.get("pdf_pages") or not record.get("source_nodes"):
            issues.append({"segment_id": identifier, "issue": "missing page provenance"})
        if not record.get("section_path"):
            issues.append({"segment_id": identifier, "issue": "missing section_path"})
        if record.get("text_coverage", 0) < 0.90:
            issues.append({"segment_id": identifier, "issue": "low text coverage"})
        if quantities(record.get("source_text", "")) != quantities(record.get("english", "")):
            issues.append({"segment_id": identifier, "issue": "numeric value mismatch"})
        if "�" in record.get("english", ""):
            issues.append({"segment_id": identifier, "issue": "replacement character"})
    report = {"artifact": "converted/full_segments.json", "records": len(records),
              "unique_segment_ids": len(seen), "issues": issues}
    write_json(ROOT / "data/converted/full/conversion_audit.json", report)
    return report


def translation_issues(source, target):
    by_id = {}
    expected = {r["segment_id"] for r in source}
    issues = []
    for item in target:
        identifier = item.get("segment_id")
        if identifier in by_id or identifier not in expected:
            issues.append({"segment_id": identifier, "issue": "duplicate or unknown translation"})
        by_id[identifier] = item
    for record in source:
        identifier = record["segment_id"]
        translated = by_id.get(identifier)
        if not translated:
            issues.append({"segment_id": identifier, "issue": "missing translation"})
            continue
        if any(record.get(k) != translated.get(k) for k in ("english", "source_sha256", "pdf_pages", "plan_id")):
            issues.append({"segment_id": identifier, "issue": "translation source mismatch"})
        try:
            validate_translation(record, translated)
        except ValueError as exc:
            issues.append({"segment_id": identifier, "issue": str(exc)})
            continue
        english = re.sub(r"\b(?:does|do) not cover\b", "not covered", record["english"], flags=re.I)
        for term, alternatives in TERM_RULES.items():
            if re.search(rf"\b{re.escape(term)}\b", english, re.I) and not any(value in translated["chinese"] for value in alternatives):
                issues.append({"segment_id": identifier, "issue": f"missing semantic marker: {term}"})
    return issues


def translation_audit():
    source = read_json(ROOT / "data/converted/full/full_segments.json")["records"]
    target = read_json(ROOT / "data/translated/full/full_segments.json")["records"]
    issues = translation_issues(source, target)
    report = {"artifact": "translated/full_segments.json", "source_records": len(source),
              "translated_records": len(target), "issues": issues}
    write_json(ROOT / "data/translated/full/translation_audit.json", report)
    return report


def _filtered_titles(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if len(lines) > 1 and lines[-1] == "重要计划信息：" + lines[-2].lstrip("#").strip():
        lines.pop()
    return all(re.match(r"^#{1,6}\s+\S", line) for line in lines)


def index_audit():
    source = read_json(ROOT / "data/translated/full/full_segments.json")
    folder = active_index_dir(root=ROOT)
    manifest = read_json(folder / "manifest.json")
    chunks = read_json(folder / "chunks.json")
    filtered = manifest.get("chunking") == "h1b"
    required = {"chunk_id", "segment_id", "chinese", "text", "pdf_pages", "source_file",
                "source_sha256", "section_path"}
    issues = []
    pages = {record["segment_id"]: record for record in source["records"]}
    if filtered and digest(chunks) != manifest.get("chunks_sha256"):
        issues.append({"issue": "H1-B chunk fingerprint mismatch"})
    offsets = dict.fromkeys(pages, 0)
    required.update({"chinese_span", "context_span", "english", "plan_id"})
    for chunk in chunks:
        missing = sorted(required - set(chunk))
        if missing:
            issues.append({"chunk_id": chunk.get("chunk_id"), "issue": f"missing fields: {missing}"})
            continue
        sid = chunk["segment_id"]
        if sid not in pages:
            issues.append({"chunk_id": chunk.get("chunk_id"), "issue": "unknown segment_id"})
            continue
        page = pages[sid]
        if not chunk["pdf_pages"] or any(chunk[k] != page[k] for k in ("pdf_pages", "source_sha256", "chinese", "english", "source_file", "plan_id")):
            issues.append({"chunk_id": chunk["chunk_id"], "issue": "stale page or provenance"})
        if any(not isinstance(span, list) or len(span) != 2 or not all(isinstance(x, int) for x in span)
               for span in (chunk["chinese_span"], chunk["context_span"])):
            issues.append({"chunk_id": chunk["chunk_id"], "issue": "invalid span"})
            continue
        start, end = chunk["chinese_span"]
        context, stop = chunk["context_span"]
        gap = page["chinese"][offsets[sid]:start]
        if (not 0 <= context <= start < end <= len(page["chinese"]) or stop != end
                or (start != offsets[sid] and not (filtered and _filtered_titles(gap)))
                or chunk["chunk_id"] != f"{sid}:{start}:{end}"
                or chunk["text"].partition("\n")[2] != page["chinese"][context:end]):
            issues.append({"chunk_id": chunk["chunk_id"], "issue": "index span or text mismatch"})
        offsets[sid] = end
    for sid, offset in offsets.items():
        tail = pages[sid]["chinese"][offset:]
        if tail and not (filtered and _filtered_titles(tail)):
            issues.append({"segment_id": sid, "issue": "incomplete index coverage"})
    if manifest.get("scope") != source.get("scope"):
        issues.append({"issue": "index scope mismatch"})
    report = {"artifact": "index", "chunks": len(chunks), "manifest": manifest, "issues": issues}
    output = ROOT / "output/audit" / folder.name if filtered else ROOT / "data/index"
    write_json(output / "index_audit.json", report)
    return report


def run_all():
    reports = {"conversion": conversion_audit(), "translation": translation_audit(), "index": index_audit()}
    write_json(ROOT / "data/a_layer_audit.json", reports)
    print(json.dumps({name: {"issues": len(report["issues"])} for name, report in reports.items()}, ensure_ascii=False))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.parse_args()
    run_all()
