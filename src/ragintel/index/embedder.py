"""Text embedding behind a small port, with an on-disk cache.

``FastEmbedEmbedder`` runs an ONNX model locally (no API cost, reproducible). ``HashingEmbedder`` is a
deterministic bag-of-words stand-in used by tests. ``CachedEmbedder`` keys vectors by
sha256(model, text) in SQLite, so re-indexing after a parser or chunking change only embeds new text.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

Matrix = npt.NDArray[np.float32]

BGE_QUERY_PREFIX: Final = "Represent this sentence for searching relevant passages: "
EMBED_BATCH: Final = 64


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Matrix: ...


def onnx_providers() -> list[str] | None:
    """CoreML (Apple Neural Engine/GPU) when available, else ONNX Runtime's default CPU provider.

    CoreML is ~5x faster for bulk embedding on Apple Silicon; vectors match CPU output to ~5e-4.
    """
    import onnxruntime  # noqa: PLC0415

    if "CoreMLExecutionProvider" in onnxruntime.get_available_providers():
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return None


def l2_normalize(m: Matrix) -> Matrix:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.maximum(norms, 1e-12)).astype(np.float32)


class FastEmbedEmbedder:
    def __init__(self, model_name: str, query_prefix: str = "", threads: int | None = None) -> None:
        from fastembed import TextEmbedding  # noqa: PLC0415 - heavy import, loaded only when used

        self._model = TextEmbedding(model_name=model_name, threads=threads, providers=onnx_providers())
        self._name = model_name
        self._prefix = query_prefix
        self._dim = int(self.embed_query("probe").shape[-1])

    @property
    def model_id(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = list(self._model.embed(list(texts), batch_size=EMBED_BATCH))
        return l2_normalize(np.asarray(vecs, dtype=np.float32))

    def embed_query(self, text: str) -> Matrix:
        vec = next(iter(self._model.embed([self._prefix + text])))
        return l2_normalize(np.asarray(vec, dtype=np.float32))


class HashingEmbedder:
    """Deterministic feature-hashing embedder for tests: similar word sets give similar vectors."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    @property
    def model_id(self) -> str:
        return f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def _one(self, text: str) -> Matrix:
        v = np.zeros(self._dim, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            h = int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "little")
            v[h % self._dim] += 1.0 if (h >> 32) & 1 else -1.0
        return l2_normalize(v)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.stack([self._one(t) for t in texts])

    def embed_query(self, text: str) -> Matrix:
        return self._one(text)


class CachedEmbedder:
    """Wraps an embedder with a persistent cache for document vectors (queries are not cached)."""

    def __init__(self, inner: Embedder, cache_path: Path) -> None:
        self._inner = inner
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_path)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB NOT NULL)")

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dim(self) -> int:
        return self._inner.dim

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._inner.model_id}\0{text}".encode()).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        keys = [self._key(t) for t in texts]
        found: dict[str, Matrix] = {}
        for i in range(0, len(keys), 500):
            batch = keys[i : i + 500]
            marks = ",".join("?" * len(batch))
            for key, blob in self._db.execute(f"SELECT key, vec FROM emb WHERE key IN ({marks})", batch):  # noqa: S608
                found[key] = np.frombuffer(blob, dtype=np.float32)
        missing = [i for i, k in enumerate(keys) if k not in found]
        if missing:
            fresh = self._inner.embed_documents([texts[i] for i in missing])
            rows = [(keys[i], fresh[j].tobytes()) for j, i in enumerate(missing)]
            self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)", rows)
            self._db.commit()
            for j, i in enumerate(missing):
                found[keys[i]] = fresh[j]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([found[k] for k in keys]).astype(np.float32)

    def embed_query(self, text: str) -> Matrix:
        return self._inner.embed_query(text)
