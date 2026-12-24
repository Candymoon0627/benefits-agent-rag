"""Persistent Chinese embeddings + BM25/RRF, with plan and PDF-page provenance."""

import argparse
import importlib.metadata
import re
from pathlib import Path

from benefits.common import ROOT, config, digest, read_json, write_json
from benefits.index_registry import read_index_pointer, snapshot_index
from benefits.observability import Observability
from benefits.retrieval_text import bm25_tokenizers, expand_acronyms, g2_dense_query, g3_acronyms, tokenize

CHUNKING_VERSION = "markdown-sections-v1"
INDEX_FORMAT_VERSION = "index-manifest-v2"
RETRIEVAL_CONFIG = {
    "ranker": "bm25+dense+rrf",
    "rrf_k": 60,
    "max_k": 6,
    "plan_filter": "exact_plan_id_before_ranking",
    "segment_deduplication": "one_chunk_per_segment_first_rank",
}
H1_RETRIEVAL = {
    **RETRIEVAL_CONFIG, "profile": "H1-B", "default_k": 6,
    "segment_deduplication": "cap_per_segment", "page_cap": 3,
    "bm25": "combined_v2_f2", "dense_query": "g3",
}


def model_source():
    name = config()["embedding_model"]
    bundled = ROOT / "data/encoder" / name
    if bundled.is_dir():
        return str(bundled)
    # Read-only reuse of an existing public model snapshot; never share the old index.
    existing = Path.home() / ".cache/huggingface/hub" / ("models--" + name.replace("/", "--")) / "snapshots"
    if existing.exists():
        snapshots = sorted(path for path in existing.iterdir() if (path / "config.json").exists())
        if snapshots:
            return str(snapshots[-1])
    return name


def _contains_markdown_table(text):
    return bool(re.search(r"(?m)^\s*\|.*\|\s*$\n\s*\|?\s*:?-{3,}", text))


_HEADING = re.compile(r"(?m)^#{1,6}\s+.+?(?:\r?\n|$)")


def _markdown_sections(source, base_section, *, merge_headings=False, respect_levels=False):
    """Return heading-aware ranges while preserving the original source exactly."""
    lines = list(_HEADING.finditer(source))
    if not lines:
        return [(0, len(source), base_section, False, 0)]
    sections = []
    path = []
    first = lines[0].start()
    if first:
        sections.append((0, first, base_section, False, 0))
    pending = []
    for index, match in enumerate(lines):
        hashes, title = re.match(r"^(#+)\s+(.+?)(?:\r?\n|$)", match.group()).groups()
        level = len(hashes)
        if respect_levels:
            while path and path[-1][0] >= level:
                path.pop()
        else:
            path = path[: level - 1]
        path.append((level, title.strip()))
        end = lines[index + 1].start() if index + 1 < len(lines) else len(source)
        title_path = " > ".join(name for _, name in path)
        body_start = match.start()
        if merge_headings:
            body = source[match.end():end].lstrip()
            if not body:
                pending.append((match.start(), end, title_path, False, match.start()))
                continue
            body_start = end - len(body)
        start = pending[0][0] if pending else match.start()
        pending.clear()
        sections.append((start, end, title_path, _contains_markdown_table(source[start:end]), body_start))
    # Without a body on this page there is no same-page merge target.
    sections.extend(pending)
    return sections


def _token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True))


def _preceding_overlap(source, start, overlap, tokenizer, lower_bound=0):
    if start <= lower_bound or overlap <= 0:
        return start
    low, high = lower_bound, start
    while low <= high:
        middle = (low + high) // 2
        if _token_count(tokenizer, source[middle:start]) <= overlap:
            high = middle - 1
        else:
            low = middle + 1
    return low


def split_record(record, tokenizer, limit=320, overlap=40, *, merge_headings=False, first_heading=None,
                 respect_levels=False):
    source = record["chinese"]
    sections = _markdown_sections(source, str(record["section_path"]), merge_headings=merge_headings,
                                  respect_levels=respect_levels)
    output = []
    for section_start, section_end, section_title, has_table, body_start in sections:
        start = section_start
        while start < section_end:
            title = first_heading if start == 0 and first_heading else section_title
            prefix = f"方案：{record['plan_id']}；记录：{record['segment_id']}；章节：{title[-240:]}\n"
            if limit - len(tokenizer.encode(prefix, add_special_tokens=True)) < 32:
                raise ValueError("Heading too long for embedding window")
            context_start = _preceding_overlap(source, start, overlap, tokenizer, section_start)
            low, high = start + 1, section_end
            while low <= high:
                middle = (low + high) // 2
                candidate = prefix + source[context_start:middle]
                if _token_count(tokenizer, candidate) <= limit:
                    low = middle + 1
                else:
                    high = middle - 1
            end = high
            if end <= start:
                raise ValueError("Text cannot fit embedding window")
            if end <= body_start:
                raise ValueError("Headings leave no room for body text")
            if end < section_end and not has_table:
                boundaries = [match.end() for match in re.finditer(r"\n\n|[。！？]", source[start:end])]
                if boundaries and boundaries[-1] >= (end - start) // 2:
                    candidate_end = start + boundaries[-1]
                    if candidate_end > body_start and _token_count(tokenizer, prefix + source[context_start:candidate_end]) <= limit:
                        end = candidate_end
            text = prefix + source[context_start:end]
            chunk = {**record, "section_path": title,
                     "chunk_id": f"{record['segment_id']}:{start}:{end}",
                     "text": text, "chinese_span": [start, end],
                     "context_span": [context_start, end], "has_table": has_table}
            output.append(chunk)
            start = end
    return output


def split_with_inherited_headings(pages, tokenizer, limit=320, *, orphan_only=False, respect_levels=False,
                                  repeated_titles=False):
    """Use the previous section only for leading prose. Keep every source span page-local."""
    previous = None
    path = []
    for page in pages:
        source = page["chinese"]
        headings = list(_HEADING.finditer(source))
        repeated = None
        if repeated_titles and orphan_only and headings and page["pdf_pages"] != [1]:
            last = headings[-1]
            title = last.group().lstrip("#").strip()
            # Match the entire tail so even a single sentence of coverage stays searchable.
            if source[last.end():].strip() == f"重要计划信息：{title}":
                repeated = last
        if (previous is None or any(previous[k] != page[k] for k in ("source_id", "source_sha256", "plan_id"))
                or previous["pdf_pages"][0] + 1 != page["pdf_pages"][0]):
            path = []
        end = headings[0].start() if headings else len(source)
        inherit = bool(path and source[:end].strip())
        inherited = " > ".join(title for _, title, _ in path) if inherit else None
        record = {**page, "section_path": inherited} if inherit and not orphan_only else page
        for chunk in split_record(record, tokenizer, limit, merge_headings=True,
                                  first_heading=inherited if orphan_only else None, respect_levels=respect_levels):
            start, stop = chunk["chinese_span"]
            if inherit and start < end and (not orphan_only or start == 0):
                chunk["heading_source"] = [ref for _, _, ref in path]
            chunk["retrievable"] = bool(_HEADING.sub("", source[start:stop]).strip())
            if repeated and start <= repeated.start() and stop == len(source):
                chunk["retrievable"] = False
            yield chunk

        # An orphan can only link two adjacent pages and must have no body on its own page.
        if orphan_only:
            path = []
            if repeated:
                headings = [repeated]
            elif not headings or source[headings[-1].end():].strip():
                headings = []
        # Do not carry a cover title into a disclaimer or across a blank page.
        if not source.strip() or (page["pdf_pages"] == [1] and
                                  not _HEADING.sub("", source).replace("<!-- image -->", "").strip()):
            path = []
        elif headings:
            if not inherit:
                path = []
            for heading in headings:
                line = heading.group().rstrip("\r\n")
                level = len(line) - len(line.lstrip("#"))
                while path and path[-1][0] >= level:
                    path.pop()
                title = line[level:].strip()
                if path and path[-1][1] == title:
                    continue
                ref = {"segment_id": page["segment_id"], "chinese_span": [heading.start(), heading.start() + len(line)]}
                path.append((level, title, ref))
        previous = page


def split_plus_p89(chunks):
    """Apply the reviewed H1-B paragraph boundary to the frozen Plus document."""
    for i, chunk in enumerate(chunks):
        if chunk["chunk_id"] != "plus:p89:470:723":
            continue
        start, end = chunk["chinese_span"]
        context = chunk["context_span"][0]
        source = chunk["chinese"]
        cut = 586
        if not source[cut - 2:end].startswith("\n\n如果您对投诉或申诉的结果不满意"):
            raise ValueError("Review changed Plus p89 paragraph boundary")
        prefix = chunk["text"].partition("\n")[0] + "\n"
        # Keep the original overlap only on the first paragraph.
        parts = [dict(chunk, chunk_id=f"{chunk['segment_id']}:{a}:{b}", chinese_span=[a, b],
                      context_span=[ctx, b], text=prefix + source[ctx:b])
                 for a, b, ctx in ((start, cut, context), (cut, end, cut))]
        return chunks[:i] + parts + chunks[i + 1:]
    raise ValueError("Review missing Plus p89 source chunk")


class Retriever:
    def __init__(self, *, observability=None, index_id=None):
        import numpy as np
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.np = np
        self.encoder = SentenceTransformer(model_source(), device="cpu")
        self.encoder.max_seq_length = min(512, self.encoder.max_seq_length)
        self.tokenizer = self.encoder.tokenizer
        pointer = read_index_pointer(root=ROOT)
        requested_id = index_id or (pointer or {}).get("current_index_id")
        explicit_index = index_id is not None
        if requested_id:
            version_dir = ROOT / "data" / "index_versions" / requested_id
            version_manifest = version_dir / "manifest.json"
            version_chunks = version_dir / "chunks.json"
            version_vectors = version_dir / "embeddings.npy"
            if all(path.is_file() for path in (version_manifest, version_chunks, version_vectors)):
                import numpy as np
                from rank_bm25 import BM25Okapi
                manifest = read_json(version_manifest)
                self.chunks = read_json(version_chunks)
                self.vectors = np.load(version_vectors, allow_pickle=False)
                expected_shape = tuple(manifest.get("embedding_shape", (len(self.chunks), self.encoder.get_embedding_dimension())))
                if self.vectors.ndim != 2 or self.vectors.shape != expected_shape or self.vectors.shape[0] != len(self.chunks):
                    raise ValueError("Versioned embedding shape does not match manifest and chunks")
                for path in (version_chunks, version_vectors):
                    expected_hash = manifest.get("artifact_hashes", {}).get(path.name)
                    if expected_hash and expected_hash != digest(path.read_bytes()):
                        raise ValueError(f"Versioned artifact hash mismatch: {path.name}")
                self.by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
                split = tokenize
                if manifest.get("chunking") == "h1b" or manifest.get("retrieval", {}).get("profile") == "H1-B":
                    if (manifest.get("retrieval") != H1_RETRIEVAL or manifest["index_id"] != requested_id
                            or manifest.get("chunking") != "h1b" or manifest["model"] != config()["embedding_model"]
                            or manifest["chunks"] != len(self.by_id) or len(self.by_id) != len(self.chunks)
                            or manifest.get("embedding_shape") != [len(self.chunks), self.encoder.get_embedding_dimension()]
                            or not all(manifest.get("artifact_hashes", {}).get(p.name)
                                       for p in (version_chunks, version_vectors))):
                        raise ValueError("Incompatible H1-B index")
                    words = manifest["dictionaries"]
                    if digest(words) != manifest["dictionaries_sha256"]:
                        raise ValueError("H1-B dictionary mismatch")
                    split, self.query_tokens = bm25_tokenizers("combined_v2", words)
                    self.acronyms = g3_acronyms(words)
                self.bm25 = BM25Okapi([split(chunk["text"]) for chunk in self.chunks])
                self.index_id = manifest["index_id"]
                self.index_dir = version_dir
                self.scope = manifest.get("scope", "index manifest scope")
                self.retrieval_config = manifest.get("retrieval", RETRIEVAL_CONFIG)
                self.trace = []
                self.observability = observability
                has_integrity = "artifact_hashes" in manifest and "embedding_shape" in manifest
                if manifest.get("retrieval") in (RETRIEVAL_CONFIG, H1_RETRIEVAL) and has_integrity:
                    return
                if explicit_index:
                    # Legacy snapshots remain replayable by their immutable ID. The
                    # current pointer never selects this compatibility path.
                    return
                raise ValueError(f"Current index lacks reproducibility metadata: {requested_id}")
            raise FileNotFoundError(f"Versioned index not found: {requested_id}")
        source = read_json(ROOT / "data/translated/full/full_segments.json")
        from benefits.audit import translation_audit
        review = translation_audit()
        if review["issues"]:
            raise ValueError(f"Translation audit failed before indexing: {review['issues'][0]}")
        source_records = source["records"]
        if not source_records:
            raise ValueError("All translated records require human review")
        self.chunks = [chunk for record in source_records for chunk in split_record(record, self.tokenizer, min(320, self.encoder.max_seq_length))]
        if not self.chunks:
            raise ValueError("Cannot index an empty corpus")
        if any(len(self.tokenizer.encode(c["text"], add_special_tokens=True)) > self.encoder.max_seq_length for c in self.chunks):
            raise ValueError("Chunk would be silently truncated")
        self.by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        self.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in self.chunks])
        key = digest({"index_format": INDEX_FORMAT_VERSION, "chunks": self.chunks, "chunking": CHUNKING_VERSION, "model": config()["embedding_model"],
                      "resolved_source": model_source(), "sentence_transformers": importlib.metadata.version("sentence-transformers"),
                      "max_seq_length": self.encoder.max_seq_length, "retrieval": RETRIEVAL_CONFIG})
        folder = ROOT / "data/index"
        folder.mkdir(parents=True, exist_ok=True)
        manifest = folder / "manifest.json"
        vector_file = folder / "embeddings.npy"
        if manifest.exists() and vector_file.exists() and read_json(manifest)["index_key"] == key:
            self.vectors = np.load(vector_file, allow_pickle=False)
            if self.vectors.shape != (len(self.chunks), self.encoder.get_embedding_dimension()):
                raise ValueError("Cached embedding dimensions do not match corpus")
            current_manifest = read_json(manifest)
        else:
            self.vectors = self.encoder.encode([c["text"] for c in self.chunks], normalize_embeddings=True, show_progress_bar=True)
            np.save(vector_file, self.vectors)
            current_manifest = {"index_key": key, "chunks": len(self.chunks), "chunking": CHUNKING_VERSION, "model": config()["embedding_model"], "max_seq_length": self.encoder.max_seq_length, "scope": source["scope"], "excluded_records": [], "retrieval": RETRIEVAL_CONFIG}
            write_json(manifest, current_manifest)
        self.index_id = current_manifest.get("index_id") or f"{CHUNKING_VERSION}-{key[:16]}"
        if current_manifest.get("index_id") != self.index_id:
            current_manifest = {**current_manifest, "index_id": self.index_id}
            write_json(manifest, current_manifest)
        write_json(folder / "chunks.json", self.chunks)
        self.index_id, self.index_dir, current_manifest = snapshot_index(folder, root=ROOT)
        self.scope = current_manifest.get("scope", source["scope"])
        self.retrieval_config = current_manifest.get("retrieval", RETRIEVAL_CONFIG)
        self.trace = []
        self.observability = observability

    @property
    def default_k(self):
        return self.retrieval_config.get("default_k", 4)

    def search(self, query, plan_id=None, k=None, *, diagnostics=False):
        if not isinstance(query, str) or not query.strip():
            return []
        if plan_id not in (None, "plus", "standard", "shared", "perks"):
            raise ValueError("Unknown plan_id")
        query = query.strip()
        if k is None:
            k = self.default_k
        attributes = {"index_id": self.index_id, "plan_id": plan_id, "retrieval.k": k, "query": query}
        span_context = self.observability.span("RETRIEVER", "retriever.search", attributes) if self.observability else None
        if span_context is None:
            from contextlib import nullcontext
            span_context = nullcontext(None)
        with span_context as span:
            return self._search(query, plan_id, k, span, diagnostics)

    def _search(self, query, plan_id, k, span, diagnostics):
        import time
        started = time.perf_counter()
        if self.retrieval_config.get("profile") == "H1-B":
            lexical = self.bm25.get_scores(self.query_tokens(query))
            dense_query = expand_acronyms(g2_dense_query(query), self.acronyms)
        else:
            lexical = self.bm25.get_scores(tokenize(query))
            dense_query = query
        vector = self.encoder.encode(dense_query, normalize_embeddings=True)
        dense = self.vectors @ vector
        candidates = [i for i, chunk in enumerate(self.chunks) if plan_id is None or chunk["plan_id"] == plan_id]
        bm_rank = {index: rank for rank, index in enumerate(sorted(candidates, key=lambda i: -lexical[i]), 1)}
        dense_rank = {index: rank for rank, index in enumerate(sorted(candidates, key=lambda i: -dense[i]), 1)}
        retrieval = self.retrieval_config
        rrf_k = retrieval["rrf_k"]
        scores = {i: (1 / (rrf_k + bm_rank[i]) if lexical[i] > 0 else 0) + 1 / (rrf_k + dense_rank[i]) for i in candidates}
        selected, counts = [], {}
        policy = retrieval["segment_deduplication"]
        cap = 1 if policy == "one_chunk_per_segment_first_rank" else retrieval.get("page_cap")
        if policy == "none":
            cap = None
        for i in sorted(candidates, key=lambda i: -scores[i]):
            page = self.chunks[i]["segment_id"]
            if cap is not None and counts.get(page, 0) >= cap:
                continue
            selected.append(i)
            counts[page] = counts.get(page, 0) + 1
            if len(selected) >= max(1, min(k, retrieval["max_k"])):
                break
        hits = [{"citation_id": self.chunks[i]["chunk_id"], "text": self.chunks[i]["text"],
                 "chinese": self.chunks[i]["chinese"], "section_path": self.chunks[i]["section_path"],
                 "english": self.chunks[i]["english"], "source_id": self.chunks[i]["source_id"],
                 "plan_id": self.chunks[i]["plan_id"], "pdf_pages": self.chunks[i]["pdf_pages"],
                 "source_file": self.chunks[i]["source_file"], "source_url": self.chunks[i]["source_url"],
                 "source_sha256": self.chunks[i]["source_sha256"], "segment_id": self.chunks[i]["segment_id"],
                 "score": round(scores[i], 6), "rank": rank + 1, "index_id": self.index_id}
                for rank, i in enumerate(selected)]
        if diagnostics:
            for hit, i in zip(hits, selected):
                hit.update(bm25_score=float(lexical[i]), bm25_rank=bm_rank[i],
                           dense_score=float(dense[i]), dense_rank=dense_rank[i])
        event = {"query": query, "plan_id": plan_id, "k": k, "index_id": self.index_id,
                 "hits": [{"chunk_id": h["citation_id"], "segment_id": h["segment_id"], "rank": h["rank"], "score": h["score"]} for h in hits],
                 "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)}
        self.trace.append(event)
        if span:
            span.set_output(event)
        return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="两种保险方案的免赔额和自付上限有什么不同？")
    args = parser.parse_args()
    retriever = Retriever()
    for plan in ("plus", "standard"):
        print(plan, [(h["citation_id"], h["pdf_pages"]) for h in retriever.search(args.query, plan)], flush=True)
