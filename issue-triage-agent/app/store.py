"""A tiny file-backed vector store (cosine similarity with numpy).

Good enough for thousands of chunks. Swap for Qdrant/pgvector when you outgrow it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class VectorStore:
    def __init__(self, embed_model: str = ""):
        self.embed_model = embed_model
        self.chunks: list[dict[str, Any]] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[dict[str, Any]], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        vectors = np.asarray(vectors, dtype=np.float32)
        self.vectors = vectors if self.vectors.size == 0 else np.vstack([self.vectors, vectors])
        self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int = 4, kind: str | None = None) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        scores = self.vectors @ np.asarray(query_vec, dtype=np.float32)
        results: list[dict[str, Any]] = []
        for i in np.argsort(-scores):
            chunk = self.chunks[int(i)]
            if kind and chunk.get("kind") != kind:
                continue
            results.append({**chunk, "score": float(scores[i])})
            if len(results) >= k:
                break
        return results

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        meta = {"embed_model": self.embed_model, "chunks": self.chunks}
        (directory / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        meta = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        store = cls(meta.get("embed_model", ""))
        store.chunks = meta["chunks"]
        store.vectors = np.load(directory / "vectors.npy")
        return store
