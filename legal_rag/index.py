"""Persistent index: Chroma (dense) + chunk store (for BM25), updated incrementally by hash."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from legal_rag.chunking import Chunk
from legal_rag.embedding import Embedder

COLLECTION = "chunks"
CHUNKS_FILE = "chunks.jsonl"
_BATCH = 512


@dataclass
class IngestStats:
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0

    @property
    def embedded(self) -> int:
        return self.added + self.updated


def _client(index_dir: Path) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=str(index_dir / "chroma"),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _collection(client: chromadb.ClientAPI, embedder_name: str):
    # cosine space; the embedder name is stored so an index is never queried with another model
    return client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine", "embedder": embedder_name}
    )


def build_index(
    chunks: list[Chunk], embedder: Embedder, index_dir: Path, show_progress: bool = False
) -> IngestStats:
    """Add new chunks, re-embed only chunks whose content_hash changed, drop vanished ones."""
    index_dir.mkdir(parents=True, exist_ok=True)
    client = _client(index_dir)
    col = _collection(client, embedder.name)
    stored_embedder = (col.metadata or {}).get("embedder")
    if stored_embedder != embedder.name:
        raise RuntimeError(
            f"index was built with embedder {stored_embedder!r}, not {embedder.name!r}; "
            "delete the index directory to rebuild"
        )

    existing: dict[str, str] = {}
    got = col.get(include=["metadatas"])
    for cid, meta in zip(got["ids"], got["metadatas"], strict=True):
        existing[cid] = (meta or {}).get("content_hash", "")

    new_ids = {c.chunk_id for c in chunks}
    stats = IngestStats()
    todo: list[Chunk] = []
    for c in chunks:
        old = existing.get(c.chunk_id)
        if old is None:
            stats.added += 1
            todo.append(c)
        elif old != c.content_hash:
            stats.updated += 1
            todo.append(c)
        else:
            stats.unchanged += 1

    gone = [cid for cid in existing if cid not in new_ids]
    for i in range(0, len(gone), _BATCH):
        col.delete(ids=gone[i : i + _BATCH])
    stats.removed = len(gone)

    for i in range(0, len(todo), _BATCH):
        batch = todo[i : i + _BATCH]
        vecs = embedder.encode([c.text for c in batch], show_progress=show_progress)
        col.upsert(
            ids=[c.chunk_id for c in batch],
            embeddings=vecs.tolist(),
            documents=[c.text for c in batch],
            metadatas=[c.metadata() for c in batch],
        )

    with (index_dir / CHUNKS_FILE).open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return stats


def load_chunks(index_dir: Path) -> list[Chunk]:
    path = index_dir / CHUNKS_FILE
    if not path.exists():
        raise FileNotFoundError(f"no index at {index_dir}; run `legal-rag ingest` first")
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def open_collection(index_dir: Path, embedder_name: str):
    return _collection(_client(index_dir), embedder_name)
