"""Docling pilot conversion with explicit sample-page -> original-page mapping."""

import argparse
import importlib.metadata
import re
from pathlib import Path

from benefits.common import ROOT, digest, read_json, write_json
from benefits.sources import PILOT_PAGES

PAGE_EXPORT_VERSION = "provenance-spans-v1"
FULL_PAGE_EXPORT_VERSION = "provenance-spans-v4"


def export_page_markdown(document, page_no):
    # Docling's page filter uses only the first provenance entry of a merged node.
    page_document = document.model_copy(deep=True)
    for item in page_document.texts:
        if len({prov.page_no for prov in item.prov}) < 2:
            continue
        spans = [prov for prov in item.prov if prov.page_no == page_no]
        if not spans:
            continue
        parts, offset = [], 0
        for prov in spans:
            start, end = prov.charspan
            if not 0 <= start < end or end > len(item.text) + 3:
                raise ValueError(f"Invalid provenance span: {item.self_ref}, page {page_no}")
            end = min(end, len(item.text))
            if start >= end:
                continue
            text = item.text[start:end]
            parts.append(text)
            prov.charspan = (offset, offset + len(text))
            offset += len(text) + 1
        item.text = " ".join(parts)
        item.orig = item.text
        item.prov = spans
    return page_document.export_to_markdown(page_no=page_no).replace("��", "•").strip()


def page_section_path(markdown, previous_section, source_id):
    headings = [line.lstrip("# ").strip() for line in markdown.splitlines()
                if line.startswith("#") and line.lstrip("# ").strip()]
    if headings:
        return " > ".join(headings)
    return previous_section or source_id


def source_pages(source_nodes, fallback_page):
    """Return every physical page represented by the provenance nodes."""
    pages = {int(node["page_no"]) for node in source_nodes if "page_no" in node}
    for node in source_nodes:
        pages.update(int(page) for page in node.get("provenance_pages", []))
    pages = sorted(pages)
    return pages or [fallback_page]


def quality_metrics(source_text, markdown):
    original_words = set(re.findall(r"[a-z]{3,}", source_text.lower()))
    converted_words = set(re.findall(r"[a-z]{3,}", markdown.lower()))
    coverage = len(original_words & converted_words) / max(1, len(original_words))
    original_numbers = set(re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?", source_text))
    converted_numbers = set(re.findall(r"\\?\$?\d[\d,]*(?:\.\d+)?%?", markdown))
    normalized_numbers = {value.replace("\\", "") for value in converted_numbers}
    missing_numbers = sorted(original_numbers - normalized_numbers)
    if coverage < 0.90:
        raise ValueError(f"Low text coverage: {coverage:.3f}")
    if missing_numbers:
        raise ValueError(f"Missing source numbers: {missing_numbers[:5]}")
    if "�" in markdown:
        raise ValueError("Converted text contains replacement characters")
    return round(coverage, 4), len(original_numbers), len(missing_numbers)


def page_source_nodes(document, page_no):
    nodes = []
    for item in document.texts:
        if not any(prov.page_no == page_no for prov in item.prov):
            continue
        for prov in item.prov:
            nodes.append({"self_ref": item.self_ref, "page_no": prov.page_no,
                          "provenance_pages": sorted({p.page_no for p in item.prov}),
                          "charspan": list(prov.charspan),
                          "bbox": prov.bbox.model_dump(mode="json")})
    return nodes


def convert_pilot():
    from pypdf import PdfReader, PdfWriter
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = False
    options.do_table_structure = True
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    manifest = read_json(ROOT / "data/source_manifest.json")
    output = ROOT / "data/converted"
    output.mkdir(parents=True, exist_ok=True)
    version = importlib.metadata.version("docling")
    records = []
    for source in manifest["documents"]:
        identifier = source["id"]
        if identifier not in PILOT_PAGES:
            continue
        source_path = ROOT / source["file"]
        if digest(source_path.read_bytes()) != source["sha256"]:
            raise ValueError("Original source hash mismatch")
        selected = PILOT_PAGES[identifier]
        cache = output / f"{identifier}.pilot.pages.json"
        cache_key = digest({"source": source["sha256"], "pages": selected, "docling": version, "ocr": False,
                            "page_export": PAGE_EXPORT_VERSION})
        if cache.exists() and read_json(cache).get("cache_key") == cache_key:
            records.extend(read_json(cache)["records"])
            print(f"Cached conversion: {identifier}", flush=True)
            continue
        reader = PdfReader(source_path)
        writer = PdfWriter()
        for page_no in selected:
            writer.add_page(reader.pages[page_no - 1])
        sample = output / f"{identifier}.sample.pdf"
        with sample.open("wb") as stream:
            writer.write(stream)
        print(f"Converting {identifier}, original pages {selected}", flush=True)
        result = converter.convert(sample)
        document = result.document
        structured = document.export_to_dict()
        if len(document.pages) != len(selected):
            raise ValueError(f"Incomplete Docling conversion: {identifier}")
        write_json(output / f"{identifier}.docling.json", structured)
        current = []
        for index, original_page in enumerate(selected, 1):
            markdown = export_page_markdown(document, index)
            if not markdown:
                raise ValueError(f"Empty converted page: {identifier}:{original_page}")
            original_text = reader.pages[original_page - 1].extract_text() or ""
            coverage, _, _ = quality_metrics(original_text, markdown)
            record = {"segment_id": f"{identifier}:p{original_page}", "source_id": identifier,
                      "plan_id": source["plan_id"], "pdf_pages": [original_page],
                      "section_path": next((line.lstrip('# ').strip() for line in markdown.splitlines() if line.startswith('#')), identifier),
                      "english": markdown, "source_sha256": source["sha256"], "source_file": source["file"],
                      "source_url": source["url"], "conversion_version": version,
                      "page_export_version": PAGE_EXPORT_VERSION,
                      "text_coverage": round(coverage, 4), "source_text": original_text}
            current.append(record)
        write_json(cache, {"cache_key": cache_key, "sample_page_to_pdf_page": selected, "records": current})
        (output / f"{identifier}.pilot.en.md").write_text("\n\n".join(f"<!-- PDF page {r['pdf_pages'][0]} -->\n{r['english']}" for r in current), encoding="utf-8")
        records.extend(current)
    write_json(output / "pilot_segments.json", {"scope": "13 representative PDF pages only", "records": records})
    print(f"Converted {len(records)} original pages with provenance", flush=True)


def convert_full():
    from pypdf import PdfReader
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = False
    options.do_table_structure = True
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    manifest = read_json(ROOT / "data/source_manifest.json")
    output = ROOT / "data/converted/full"
    output.mkdir(parents=True, exist_ok=True)
    version = importlib.metadata.version("docling")
    records = []
    for source in manifest["documents"]:
        identifier = source["id"]
        source_path = ROOT / source["file"]
        if source_path.suffix.lower() != ".pdf":
            continue
        if digest(source_path.read_bytes()) != source["sha256"]:
            raise ValueError(f"Original source hash mismatch: {identifier}")
        cache = output / f"{identifier}.pages.json"
        cache_key = digest({"source": source["sha256"], "docling": version, "ocr": False,
                            "page_export": FULL_PAGE_EXPORT_VERSION})
        if cache.exists() and read_json(cache).get("cache_key") == cache_key:
            records.extend(read_json(cache)["records"])
            print(f"Cached full conversion: {identifier}", flush=True)
            continue
        reader = PdfReader(source_path)
        print(f"Converting full document: {identifier} ({len(reader.pages)} pages)", flush=True)
        result = converter.convert(source_path)
        document = result.document
        if len(document.pages) != len(reader.pages):
            raise ValueError(f"Incomplete Docling conversion: {identifier}")
        write_json(output / f"{identifier}.docling.json", document.export_to_dict())
        current, section = [], identifier
        for page_no in range(1, len(reader.pages) + 1):
            markdown = export_page_markdown(document, page_no)
            if not markdown:
                raise ValueError(f"Empty converted page: {identifier}:{page_no}")
            original_text = reader.pages[page_no - 1].extract_text() or ""
            coverage, number_count, _ = quality_metrics(original_text, markdown)
            section = page_section_path(markdown, section, identifier)
            nodes = page_source_nodes(document, page_no)
            current.append({"segment_id": f"{identifier}:p{page_no}", "source_id": identifier,
                            "plan_id": source["plan_id"], "pdf_pages": [page_no],
                            "provenance_pages": source_pages(nodes, page_no),
                            "section_path": section, "english": markdown,
                            "source_nodes": nodes,
                            "source_sha256": source["sha256"], "source_file": source["file"],
                            "source_url": source["url"], "conversion_version": version,
                            "page_export_version": FULL_PAGE_EXPORT_VERSION,
                            "text_coverage": coverage, "source_number_count": number_count,
                            "source_text": original_text})
        write_json(cache, {"cache_key": cache_key, "records": current})
        (output / f"{identifier}.en.md").write_text(
            "\n\n".join(f"<!-- PDF page {r['pdf_pages'][0]} -->\n{r['english']}" for r in current),
            encoding="utf-8")
        records.extend(current)
    write_json(output / "full_segments.json", {"scope": "all PDF source pages", "records": records})
    print(f"Converted {len(records)} original pages with provenance", flush=True)


def stage_cost_table(output):
    """Stage a separate bilingual candidate. Never change conversion caches or active indexes."""
    from pypdf import PdfReader
    from benefits.translate import validate_translation

    reviewed = read_json(ROOT / "data/reviewed_cost_table.json")
    corpus = read_json(ROOT / "data/translated/full/full_segments.json")
    page = next(r for r in corpus["records"] if r["segment_id"] == reviewed["segment_id"])
    pdf = ROOT / page["source_file"]
    if digest(pdf.read_bytes()) != reviewed["source_sha256"] or page["source_sha256"] != reviewed["source_sha256"]:
        raise ValueError("Cost table source changed")
    number, = page["pdf_pages"]
    doc = read_json(ROOT / f"data/converted/full/{page['source_id']}.docling.json")
    empty = [t for t in doc["tables"] if not t["data"]["table_cells"] and
             any(p["page_no"] == number for p in t["prov"])]
    if len(empty) != 1:
        raise ValueError("Expected exactly one empty table on the reviewed page")
    image = next(i for i in PdfReader(pdf).pages[number - 1].images if i.name == reviewed["image"])
    if digest(image.image.tobytes()) != reviewed["pixel_sha256"]:
        raise ValueError("Cost table image changed")
    for lang, field, unit, heading in [(0, "english", "Employee’s cost per paycheck", "## Next Steps"),
                                       (1, "chinese", "员工每次发薪承担的费用", "## 后续步骤")]:
        before, sep, after = page[field].partition(heading)
        if not sep or "|" in before:
            raise ValueError("Missing insertion point or table already present")
        rows = [[unit, *reviewed["columns"]], ["---"] * 3]
        rows.extend([row[lang], *row[2:]] for row in reviewed["rows"])
        table = "\n".join("| " + " | ".join(row) + " |" for row in rows)
        page[field] = before + table + "\n\n" + sep + after
    validate_translation(page, page)
    page["table_provenance"] = {**reviewed, "docling_ref": empty[0]["self_ref"], "digest": digest(reviewed)}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "full_segments.json", corpus)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Convert all PDF source pages")
    mode.add_argument("--stage-cost-table", type=Path, help="New directory for the reviewed bilingual candidate")
    arguments = parser.parse_args()
    if arguments.stage_cost_table:
        stage_cost_table(arguments.stage_cost_table)
    else:
        (convert_full if arguments.full else convert_pilot)()
