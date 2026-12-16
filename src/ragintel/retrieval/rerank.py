"""Cross-encoder reranking behind a port."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ragintel.index.embedder import onnx_providers
from ragintel.retrieval.lexical import tokenize_terms

RERANK_BATCH = 32


class Reranker(Protocol):
    @property
    def model_id(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, threads: int | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # noqa: PLC0415 - heavy import

        self._model = TextCrossEncoder(model_name=model_name, threads=threads, providers=onnx_providers())
        self._name = model_name

    @property
    def model_id(self) -> str:
        return self._name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self._model.rerank(query, list(passages), batch_size=RERANK_BATCH)]


class OverlapReranker:
    """Deterministic test double: fraction of query terms present in the passage."""

    @property
    def model_id(self) -> str:
        return "term-overlap"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        terms = set(tokenize_terms(query))
        if not terms:
            return [0.0] * len(passages)
        return [len(terms & set(tokenize_terms(p))) / len(terms) for p in passages]
