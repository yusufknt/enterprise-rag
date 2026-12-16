"""Retrieval: BM25, dense, hybrid (reciprocal rank fusion) and optional cross-encoder reranking.

Access control is a *pre*-filter in every path: BM25 filters inside the SQL query and dense search masks
the score vector before top-k, so a chunk the caller cannot read never becomes a candidate, never reaches
the reranker, and cannot influence scores or latency. As a second line, the result is re-checked
against the principal and a violation raises instead of returning data.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt

from ragintel.domain import Principal, RetrievedChunk
from ragintel.index.embedder import Embedder
from ragintel.index.store import IndexStore
from ragintel.retrieval.lexical import fts_query
from ragintel.retrieval.rerank import Reranker

NEG_INF: Final = np.float32(-np.inf)


class Mode(StrEnum):
    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


@dataclass(frozen=True)
class RetrievalConfig:
    mode: Mode = Mode.HYBRID
    rerank: bool = True
    candidates: int = 50
    rerank_depth: int = 30
    rrf_k: int = 60
    top_k: int = 10
    include_quarantined: bool = False

    @property
    def name(self) -> str:
        return f"{self.mode.value}+rerank" if self.rerank else self.mode.value

    def with_(self, **changes: object) -> RetrievalConfig:
        return replace(self, **changes)  # type: ignore[arg-type]


@dataclass
class RetrievalResult:
    hits: list[RetrievedChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def top_rerank_score(self) -> float | None:
        if not self.hits or "rerank" not in self.hits[0].scores:
            return None
        return self.hits[0].scores["rerank"]


class AccessViolationErrorError(RuntimeError):
    """A retrieved chunk is not readable by the principal. Must never happen; fail closed if it does."""


def rrf(rankings: list[list[int]], k: int) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank), rank starting at 1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, start=1):
            scores[row] = scores.get(row, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    def __init__(
        self,
        store: IndexStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        vectors: npt.NDArray[np.float32] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.vectors = np.ascontiguousarray(store.load_vectors() if vectors is None else vectors)

    def _dense(
        self, query: str, mask: npt.NDArray[np.bool_], n: int
    ) -> tuple[list[tuple[int, float]], float]:
        t0 = time.perf_counter()
        q = self.embedder.embed_query(query)
        embed_ms = (time.perf_counter() - t0) * 1000
        scores = self.vectors @ q
        scores = np.where(mask, scores, NEG_INF)
        n = min(n, int(mask.sum()))
        if n <= 0:
            return [], embed_ms
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(r), float(scores[r])) for r in top], embed_ms

    def search(self, query: str, principal: Principal, config: RetrievalConfig) -> RetrievalResult:
        timings: dict[str, float] = {}
        groups = principal.groups
        rankings: list[list[int]] = []
        per_row: dict[int, dict[str, float]] = {}

        if config.mode in (Mode.BM25, Mode.HYBRID):
            t0 = time.perf_counter()
            match = fts_query(query)
            lexical = (
                self.store.bm25(match, groups, config.candidates, config.include_quarantined) if match else []
            )
            timings["bm25"] = (time.perf_counter() - t0) * 1000
            rankings.append([r for r, _ in lexical])
            for r, s in lexical:
                per_row.setdefault(r, {})["bm25"] = s

        if config.mode in (Mode.DENSE, Mode.HYBRID):
            t0 = time.perf_counter()
            mask = self.store.allowed_mask(groups, config.include_quarantined)
            dense, embed_ms = self._dense(query, mask, config.candidates)
            timings["embed_query"] = embed_ms
            timings["dense"] = (time.perf_counter() - t0) * 1000 - embed_ms
            rankings.append([r for r, _ in dense])
            for r, s in dense:
                per_row.setdefault(r, {})["dense"] = s

        if config.mode is Mode.HYBRID:
            fused = rrf(rankings, config.rrf_k)
            for r, s in fused:
                per_row[r]["rrf"] = s
        else:
            only = rankings[0]
            key = config.mode.value
            fused = [(r, per_row[r][key]) for r in only]

        order = [r for r, _ in fused]
        score_of = dict(fused)
        if config.rerank and self.reranker is not None and order:
            t0 = time.perf_counter()
            head = order[: config.rerank_depth]
            stored = self.store.get(head)
            rerank_scores = self.reranker.score(query, [sc.indexed_text for sc in stored])
            for sc, rs in zip(stored, rerank_scores, strict=True):
                per_row[sc.row]["rerank"] = rs
                score_of[sc.row] = rs
            head_sorted = sorted(head, key=lambda r: -per_row[r]["rerank"])
            order = head_sorted + order[config.rerank_depth :]
            timings["rerank"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        top_rows = order[: config.top_k]
        hits = [
            RetrievedChunk(stored=s, score=score_of[s.row], scores=per_row[s.row])
            for s in self.store.get(top_rows)
        ]
        timings["fetch"] = (time.perf_counter() - t0) * 1000
        for h in hits:
            if not groups.intersection(h.stored.acl):
                raise AccessViolationErrorError(f"{h.chunk_id} not readable by {principal.user_id}")
        timings["total"] = sum(timings.values())
        return RetrievalResult(hits=hits, timings_ms=timings)
