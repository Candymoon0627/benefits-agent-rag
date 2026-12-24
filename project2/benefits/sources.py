"""Download only the seven approved files from a fixed upstream commit."""

import argparse
import urllib.request
from pathlib import Path

from benefits.common import ROOT, config, digest, read_json, write_json

SOURCES = [
    ("summary", "Benefit_Options.pdf", "shared", 4),
    ("plus", "Northwind_Health_Plus_Benefits_Details.pdf", "plus", 109),
    ("standard", "Northwind_Standard_Benefits_Details.pdf", "standard", 104),
    ("perks", "PerksPlus.pdf", "perks", 4),
    ("handbook", "employee_handbook.pdf", "shared", 11),
    ("roles", "role_library.pdf", "shared", 31),
    ("company", "Zava_Company_Overview.md", "shared", None),
]
PILOT_PAGES = {"summary": [3], "plus": [3, 4, 11, 12, 13], "standard": [3, 4, 11, 12, 13, 20, 21]}


def download():
    from pypdf import PdfReader

    target = ROOT / "data" / "raw"
    target.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "data" / "source_manifest.json"
    old = read_json(manifest_path) if manifest_path.exists() else {"documents": []}
    known = {row["id"]: row for row in old["documents"]}
    rows = []
    for identifier, name, plan, expected_pages in SOURCES:
        url = f"https://raw.githubusercontent.com/Azure-Samples/azure-search-openai-demo/{config()['source_commit']}/data/{name}"
        path = target / name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "BenefitsAgent-Learning/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read()
            part = path.with_suffix(path.suffix + ".part")
            part.write_bytes(raw)
            part.replace(path)
        raw = path.read_bytes()
        checksum = digest(raw)
        if identifier in known and known[identifier]["sha256"] != checksum:
            raise ValueError(f"Source changed: {name}")
        pages = len(PdfReader(path).pages) if expected_pages else None
        if expected_pages and pages != expected_pages:
            raise ValueError(f"Unexpected page count: {name}: {pages}")
        row = {"id": identifier, "file": str(path.relative_to(ROOT)), "plan_id": plan,
               "pages": pages, "sha256": checksum, "url": url, "synthetic": True,
               "commit": config()["source_commit"], "usage_notice": "Microsoft sample; AI-generated; retain original copyright/disclaimer; not a real employee policy"}
        rows.append(row)
        print(f"Verified {name}: {pages or 'Markdown'}", flush=True)
    write_json(manifest_path, {"documents": rows, "files": 7, "pdf_pages": sum(row["pages"] or 0 for row in rows)})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    download()
