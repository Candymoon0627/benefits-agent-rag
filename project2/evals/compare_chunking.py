"""Compare legacy page slicing with structured Markdown chunking on all sourced tasks."""

import json
import re
from datetime import datetime

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from benefits.common import ROOT, config, read_json, write_json
from benefits.retrieval import model_source, split_record, tokenize


def old_split_record(record, tokenizer, limit=320):
    section = str(record["section_path"])
    if len(section) > 240:
        section = section[-240:]
    prefix = f"方案：{record['plan_id']}；记录：{record['segment_id']}；章节：{section}\n"
    source, output, start = record["chinese"], [], 0
    while start < len(source):
        low, high = start + 1, len(source)
        while low <= high:
            middle = (low + high) // 2
            if len(tokenizer.encode(prefix + source[start:middle], add_special_tokens=True)) <= limit:
                low = middle + 1
            else:
                high = middle - 1
        end = high
        if end <= start:
            raise ValueError("Text cannot fit embedding window")
        if end < len(source):
            boundaries = [match.end() for match in re.finditer(r"\n\n|[。！？]", source[start:end])]
            if boundaries and boundaries[-1] >= (end - start) // 2:
                end = start + boundaries[-1]
        output.append({**record, "chunk_id": f"{record['segment_id']}:{start}:{end}",
                       "text": prefix + source[start:end], "chinese_span": [start, end]})
        start = end
    return output


def make_chunks(records, tokenizer, structured):
    splitter = split_record if structured else old_split_record
    return [chunk for record in records for chunk in splitter(record, tokenizer)]


def search(chunks, vectors, encoder, query, plan_id, k=4):
    lexical = BM25Okapi([tokenize(chunk["text"]) for chunk in chunks]).get_scores(tokenize(query))
    vector = encoder.encode(query, normalize_embeddings=True)
    dense = vectors @ vector
    candidates = [i for i, chunk in enumerate(chunks) if plan_id in (None, chunk["plan_id"])]
    bm_rank = {i: rank for rank, i in enumerate(sorted(candidates, key=lambda i: -lexical[i]), 1)}
    dense_rank = {i: rank for rank, i in enumerate(sorted(candidates, key=lambda i: -dense[i]), 1)}
    scores = {i: (1 / (60 + bm_rank[i]) if lexical[i] > 0 else 0) + 1 / (60 + dense_rank[i]) for i in candidates}
    selected, records = [], set()
    for i in sorted(candidates, key=lambda i: -scores[i]):
        if chunks[i]["segment_id"] in records:
            continue
        records.add(chunks[i]["segment_id"])
        selected.append(chunks[i]["segment_id"])
        if len(selected) >= k:
            break
    return selected


def evaluate(chunks, vectors, encoder, cases):
    rows = []
    for case in cases:
        expected = {item["segment_id"] for item in case["reference_evidence"]}
        if not expected:
            continue
        # Mirror the Agent flow by searching each referenced plan separately, then unioning hits.
        plans = {"shared" if segment_id.startswith("summary:") else segment_id.split(":", 1)[0]
                 for segment_id in expected}
        returned = set()
        for plan in plans:
            returned.update(search(chunks, vectors, encoder, case["initial_user_message"], plan))
        rows.append({"case_id": case["case_id"], "expected": sorted(expected),
                     "returned": sorted(returned), "recall": len(expected & returned) / len(expected),
                     "complete": expected <= returned})
    return rows


def main():
    source = read_json(ROOT / "data/translated/full/full_segments.json")
    cases = read_json(ROOT / "evals/datasets/benefits_tasks_v1.json")["cases"]
    encoder = SentenceTransformer(model_source(), device="cpu")
    encoder.max_seq_length = min(512, encoder.max_seq_length)
    old_chunks = make_chunks(source["records"], encoder.tokenizer, False)
    new_chunks = make_chunks(source["records"], encoder.tokenizer, True)
    old_vectors = encoder.encode([c["text"] for c in old_chunks], normalize_embeddings=True, show_progress_bar=False)
    new_vectors = encoder.encode([c["text"] for c in new_chunks], normalize_embeddings=True, show_progress_bar=False)
    old_rows = evaluate(old_chunks, old_vectors, encoder, cases)
    new_rows = evaluate(new_chunks, new_vectors, encoder, cases)

    def summary(rows, chunks):
        return {"cases_with_reference": len(rows), "mean_source_recall_at_4": sum(r["recall"] for r in rows) / len(rows),
                "complete_evidence_cases": sum(r["complete"] for r in rows), "chunks": len(chunks),
                "failed_cases": [r for r in rows if not r["complete"]]}

    report = {"scope": "50 scenarios, sourced cases only for recall metrics", "total_cases": len(cases),
              "cases_without_reference": sum(not c["reference_evidence"] for c in cases),
              "legacy_rows": old_rows, "structured_rows": new_rows,
              "legacy": summary(old_rows, old_chunks), "structured": summary(new_rows, new_chunks),
              "created_at": datetime.now().isoformat(timespec="seconds")}
    path = ROOT / "output" / f"{datetime.now():%m%d_%H%M%S}_chunking_full_comparison.json"
    write_json(path, report)
    print(json.dumps({"path": str(path), "legacy": report["legacy"], "structured": report["structured"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
