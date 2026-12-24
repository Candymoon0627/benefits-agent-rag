"""Export flat, one-strategy RAG workbooks from an offline L1 run with --legacy."""

import argparse
import json
import unicodedata
from datetime import datetime
from functools import lru_cache
from math import ceil
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.writer.theme import theme_xml

from benefits.common import ROOT, digest, read_json
from benefits.retrieval import Retriever, tokenize
from evals.run_l1 import DATASET, check_sources, legacy_replay, score

SUMMARY = ["case_id", "required_docs", "before_missing", "after_missing", "status"]
DETAIL = ["case_id", "round", "rank", "in_top4", "is_required_doc", "is_missing_doc",
          "chunk_id", "doc_id", "rrf_score", "bm25_score", "bm25_rank", "dense_score", "dense_rank",
          "overlap_tokens", "query", "chunk_title"]
YELLOW = PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid")
STILL_MISSING = PatternFill("solid", fgColor="FFFFB3B3")
CHUNK_MISS = PatternFill("solid", fgColor="FFFFD59A")
INDEX_GAP = PatternFill("solid", fgColor="FFE4CEFF")
WRAP = Alignment(wrap_text=True)


@lru_cache(maxsize=8192)
def display_width(text):
    return max((sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in line)
                for line in text.splitlines()), default=0)


def format_sheet(sheet):
    widths = [0] * sheet.max_column
    for row in sheet:
        lines = 1
        for i, cell in enumerate(row):
            width = display_width(str(cell.value)) if cell.value is not None else 0
            widths[i] = max(widths[i], width)
            if width > 60:
                cell.alignment = WRAP
                lines = max(lines, ceil(width / 56))
            if len(row) == len(DETAIL):
                if row[4].value is True:
                    cell.fill = YELLOW
                if cell.row > 1 and DETAIL[i].endswith("_score"):
                    cell.number_format = "0.000000"
        if lines > 1:
            sheet.row_dimensions[row[0].row].height = lines * 17
    for i, width in enumerate(widths, 1):
        dim = sheet.column_dimensions[get_column_letter(i)]
        dim.bestFit = True
        dim.width = min(65, max(10, width + 3))


def packed(groups):
    return json.dumps([g[0] if len(g) == 1 else g for g in groups], ensure_ascii=False)


def status(groups, before, after):
    if not groups:
        return "N/A"
    if after:
        return "STILL_MISSING" if before else "REGRESSION"
    return "FIXED" if before else "COMPLETE"


def case_table(case_id, query, groups, before, rankings):
    result = score(groups, rankings, 4)
    after = result["missing"] if result else []
    summary = [case_id, packed(groups), packed(before), packed(after), status(groups, before, after)]
    required = {page for group in groups for page in group}
    missing = {page for group in after for page in group}
    query_tokens = set(tokenize(query))
    rows = []
    for n, hits in enumerate(rankings):
        for hit in hits:
            page = hit["segment_id"]
            overlap = sorted(query_tokens.intersection(chunk_tokens(hit["text"])))
            rows.append([case_id, n, hit["rank"], hit["rank"] <= 4, page in required, page in missing,
                         hit["citation_id"], page, hit["score"],
                         float(f'{hit["bm25_score"]:.12g}'), hit["bm25_rank"],
                         float(f'{hit["dense_score"]:.12g}'), hit["dense_rank"],
                         json.dumps(overlap, ensure_ascii=False),
                         query, hit["section_path"]])
    if not rankings:
        # No historical search was recorded for this task. Retain only its actual input.
        rows.append([case_id] + [None] * (len(DETAIL) - 3) + [query, None])
    return summary, rows


@lru_cache(maxsize=2048)
def chunk_tokens(text):
    return frozenset(tokenize(text))


def chunk_highlights(report, index_id, mode):
    labels = read_json(DATASET.with_name("benefits_l1_dev_v1_structured_chunks.json"))
    if index_id != labels["index_id"]:
        return {}
    if (report["dataset_sha256"] != labels["dataset_sha256"]
            or digest(DATASET.read_bytes()) != labels["dataset_sha256"]
            or report["index_manifest"]["artifact_hashes"]["chunks.json"] != labels["chunks_sha256"]):
        raise ValueError("Chunk labels do not match the frozen dataset or index")
    result = {}
    rows = report["runs"][index_id][mode]["rows"]
    for case, row in zip(read_json(DATASET)["cases"], rows, strict=True):
        if case["case_id"] != row["case_id"]:
            raise ValueError("Chunk label case mismatch")
        fill = chunk_highlight(case["evidence_groups"], row["rankings"], labels)
        if fill:
            result[row["case_id"]] = fill
    return result


def chunk_highlight(groups, rankings, labels):
    found = {hit["citation_id"] for ranking in rankings for hit in ranking[:4]}
    missing = False
    for group in groups:
        options = [labels["evidence"][ref] for ref in group if ref not in labels["gaps"]]
        if not options:
            return INDEX_GAP
        if not any(parts and all(found.intersection(ids) for ids in parts) for parts in options):
            missing = True
    return CHUNK_MISS if missing else None


def highlight_summary(sheet, highlights):
    for row in sheet.iter_rows(min_row=2):
        if row[4].value == "N/A":
            continue
        if row[4].value == "STILL_MISSING":
            row[4].fill = STILL_MISSING
        if row[0].value in highlights:
            for cell in row[:4]:
                cell.fill = highlights[row[0].value]


def write_book(path, tables, highlights=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream, pd.ExcelWriter(stream, engine="openpyxl") as writer:
        book = writer.book
        book.loaded_theme = theme_xml.replace('typeface="Cambria"', 'typeface="Calibri"').encode()
        calc = book.calculation
        calc.calcMode, calc.iterate, calc.iterateCount, calc.iterateDelta = "autoNoTable", True, 100, 0.001
        pd.DataFrame([s for s, _ in tables], columns=SUMMARY).to_excel(writer, sheet_name="summary", index=False)
        summary = writer.sheets["summary"]
        format_sheet(summary)
        for i, (header, rows) in enumerate(tables, 2):
            name = header[0]
            pd.DataFrame(rows, columns=DETAIL).to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            format_sheet(sheet)
            for cell, target in [(summary[f"A{i}"], f"'{name}'!A1"), (sheet["A1"], f"'summary'!A{i}")]:
                cell.hyperlink = Hyperlink(ref=cell.coordinate, location=target)
                cell.style = "Normal"
        highlight_summary(summary, highlights or {})
    saved = load_workbook(path, read_only=True, data_only=True)
    try:
        if saved.sheetnames != ["summary", *[s[0] for s, _ in tables]]:
            raise ValueError(f"Sheet list mismatch: {path}")
        if list(saved["summary"].values) != [tuple(SUMMARY), *(tuple(s) for s, _ in tables)]:
            raise ValueError(f"Summary mismatch: {path}")
        for header, rows in tables:
            sheet = saved[header[0]]
            if list(sheet.values) != [tuple(DETAIL), *map(tuple, rows)]:
                raise ValueError(f"Ranking mismatch: {path} {sheet.title}")
    finally:
        saved.close()
    print(path, flush=True)


def full_ranking(engine, query, scope):
    hits = engine.search(query, plan_id=scope, k=len(engine.chunks), diagnostics=True)
    pages = {c["segment_id"] for c in engine.chunks if scope is None or c["plan_id"] == scope}
    if len(hits) != len(pages) or {h["segment_id"] for h in hits} != pages:
        raise ValueError(f"Incomplete page ranking: {scope}")
    return hits


def l1_tables(engine, run, baseline):
    tables = []
    for row, old in zip(run["rows"], baseline["rows"], strict=True):
        cid = row["case_id"]
        if any(old[key] != row[key] for key in ("case_id", "query", "expected", "scopes")):
            raise ValueError(f"Unmatched comparison: {cid}")
        rankings = []
        for scope, frozen in zip(row["scopes"], row["rankings"], strict=True):
            hits = full_ranking(engine, row["query"], scope)
            if [{k: h[k] for k in frozen[0]} for h in hits[:len(frozen)]] != frozen:
                raise ValueError(f"Frozen top hits changed: {cid} {scope}")
            rankings.append(hits)
        for k in (1, 4, 6):
            if score(row["expected"], rankings, k) != row[f"at_{k}"]:
                raise ValueError(f"Frozen score changed: {cid} @{k}")
        before = old["at_4"]["missing"] if old["at_4"] else []
        tables.append(case_table(cid, row["query"], row["expected"], before, rankings))
    return tables


def replay_engines(report):
    if digest(DATASET.read_bytes()) != report["dataset_sha256"]:
        raise ValueError("Dataset differs from frozen report")
    dataset = read_json(DATASET)
    current = Retriever(index_id=report["index_manifest"]["index_id"])
    records = read_json(ROOT / "data/translated/full/full_segments.json")["records"]
    check_sources(dataset, {r["segment_id"]: r for r in records})
    legacy = legacy_replay(current, records)
    for engine in (current, legacy):
        check_sources(dataset, {c["segment_id"]: c for c in engine.chunks})
        run = report["runs"][engine.index_id]
        if digest(engine.vectors.tobytes()) != run["vectors_sha256"] or engine.retrieval_config != run["retrieval"]:
            raise ValueError(f"Index differs from frozen report: {engine.index_id}")
        # Expand only the local replay limit. Keep the production policy and pointer untouched.
        engine.retrieval_config = {**engine.retrieval_config, "max_k": len(engine.chunks)}
    return {"structured": current, "legacy": legacy}


def export_l1(report, engines, folder):
    baseline = report["runs"][engines["legacy"].index_id]
    for strategy, engine in engines.items():
        for mode in ("given_plan", "global"):
            run = report["runs"][engine.index_id][mode]
            tables = l1_tables(engine, run, baseline[mode])
            highlights = chunk_highlights(report, engine.index_id, mode)
            write_book(folder / f"rag_debug_ranking_{strategy}_{mode}.xlsx", tables, highlights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="JSON produced by evals.run_l1 --legacy")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.output or ROOT / "output" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_l1" / "analysis"
    report = read_json(args.report)
    export_l1(report, replay_engines(report), folder)


if __name__ == "__main__":
    main()
