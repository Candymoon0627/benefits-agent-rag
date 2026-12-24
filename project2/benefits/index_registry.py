"""Immutable local index snapshots and a small current-index pointer."""

from __future__ import annotations

import shutil
from pathlib import Path

from benefits.common import ROOT, digest, read_json, write_json


def snapshot_index(source_dir, *, root=ROOT, activate=True):
    source_dir = Path(source_dir)
    manifest_path = source_dir / "manifest.json"
    chunks_path = source_dir / "chunks.json"
    vectors_path = source_dir / "embeddings.npy"
    if not all(path.is_file() for path in (manifest_path, chunks_path, vectors_path)):
        raise FileNotFoundError("An index snapshot requires manifest.json, chunks.json, and embeddings.npy")
    manifest = read_json(manifest_path)
    index_key = manifest.get("index_key")
    if not index_key:
        raise ValueError("Index manifest must contain index_key")
    index_id = manifest.get("index_id") or f"{manifest.get('chunking', 'index')}-{index_key[:16]}"
    import numpy as np
    chunks = read_json(chunks_path)
    vectors = np.load(vectors_path, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError("Index embedding shape does not match chunks")
    manifest = {**manifest, "index_id": index_id,
                "artifact_hashes": {path.name: digest(path.read_bytes()) for path in (chunks_path, vectors_path)},
                "embedding_shape": list(vectors.shape)}
    versions = Path(root) / "data" / "index_versions" / index_id
    versions.mkdir(parents=True, exist_ok=True)
    saved = versions / "manifest.json"
    if saved.exists() and read_json(saved) != manifest:
        raise ValueError(f"Immutable index snapshot already differs: {saved}")
    for source in (chunks_path, vectors_path):
        destination = versions / source.name
        if destination.exists():
            if digest(destination.read_bytes()) != manifest["artifact_hashes"][source.name]:
                raise ValueError(f"Immutable index snapshot already differs: {destination}")
        else:
            shutil.copy2(source, destination)
    if not saved.exists():
        write_json(saved, manifest)
    write_json(manifest_path, manifest)
    if activate:
        activate_index(index_id, root=root)
    return index_id, versions, manifest


def activate_index(index_id, *, root=ROOT):
    if not index_id or Path(index_id).name != index_id or index_id == "..":
        raise ValueError("Expected a snapshot ID")
    folder = Path(root) / "data" / "index_versions" / index_id
    manifest = read_json(folder / "manifest.json")
    if manifest["index_id"] != index_id:
        raise ValueError("Snapshot ID mismatch")
    for name in ("chunks.json", "embeddings.npy"):
        if digest((folder / name).read_bytes()) != manifest["artifact_hashes"][name]:
            raise ValueError(f"Snapshot hash mismatch: {name}")
    write_json(Path(root) / "data/index_current.json",
               {"current_index_id": index_id, "manifest": str((folder / "manifest.json").relative_to(root))})


def read_index_pointer(*, root=ROOT):
    pointer = Path(root) / "data" / "index_current.json"
    return read_json(pointer) if pointer.exists() else None


def active_index_dir(*, root=ROOT):
    pointer = read_index_pointer(root=root)
    if pointer is None:
        return Path(root) / "data/index"
    return Path(root) / "data/index_versions" / pointer["current_index_id"]

