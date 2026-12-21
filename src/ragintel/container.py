"""Composition root: the only place that picks concrete adapters."""

from __future__ import annotations

from functools import cached_property

from ragintel.config import (
    LLMProvider,
    ModelsConfig,
    Pricing,
    RetrievalDefaults,
    Settings,
    load_models,
    load_pricing,
    load_retrieval,
)
from ragintel.generation.answerer import Answerer, AnswererConfig
from ragintel.generation.llm import LLM, FakeLLM, GeminiLLM, RateLimit
from ragintel.index.embedder import CachedEmbedder, Embedder, FastEmbedEmbedder
from ragintel.index.store import IndexStore
from ragintel.retrieval.pipeline import Mode, RetrievalConfig, Retriever
from ragintel.retrieval.rerank import CrossEncoderReranker, Reranker


class Container:
    def __init__(self, settings: Settings | None = None, index_name: str | None = None) -> None:
        self.settings = settings or Settings()
        self.index_name = index_name or self.settings.index_name

    @cached_property
    def models(self) -> ModelsConfig:
        return load_models(self.settings)

    @cached_property
    def retrieval_defaults(self) -> RetrievalDefaults:
        return load_retrieval(self.settings)

    @cached_property
    def pricing(self) -> Pricing:
        return load_pricing(self.settings)

    @cached_property
    def embedder(self) -> Embedder:
        spec = self.models.embedding
        return CachedEmbedder(FastEmbedEmbedder(spec.model, spec.query_prefix), self.settings.embedding_cache)

    def reranker_for(self, model: str | None = None) -> Reranker:
        return CrossEncoderReranker(model or self.models.reranker.model)

    @cached_property
    def reranker(self) -> Reranker:
        return self.reranker_for()

    @cached_property
    def store(self) -> IndexStore:
        return IndexStore(self.settings.index_dir(self.index_name))

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(self.store, self.embedder, self.reranker)

    def retrieval_config(self, mode: Mode = Mode.HYBRID, rerank: bool = True) -> RetrievalConfig:
        d = self.retrieval_defaults
        return RetrievalConfig(
            mode=mode,
            rerank=rerank,
            candidates=d.candidates,
            rerank_depth=d.rerank_depth,
            rrf_k=d.rrf_k,
            top_k=d.context_k,
        )

    @cached_property
    def llm(self) -> LLM:
        if self.settings.llm_provider is LLMProvider.FAKE:
            return FakeLLM()
        limits = {m: RateLimit(rpm=r.rpm, tpm=r.tpm) for m, r in self.models.llm.rate_limits.items()}
        if (key := self.settings.gemini_api_key) is not None:
            return GeminiLLM(key.get_secret_value(), limits=limits)
        if (key := self.settings.vertex_api_key) is not None:
            return GeminiLLM(key.get_secret_value(), vertexai=True)
        if (project := self.settings.google_cloud_project) is not None:
            return GeminiLLM(project=project, location=self.settings.google_cloud_location)
        raise RuntimeError(
            "LLM_PROVIDER=gemini needs GEMINI_API_KEY, VERTEX_API_KEY or GOOGLE_CLOUD_PROJECT (with ADC)"
            " in the environment (.env)"
        )

    def answerer(self, retrieval: RetrievalConfig | None = None, **overrides: object) -> Answerer:
        d = self.retrieval_defaults
        gen = self.models.llm.generator
        cfg = AnswererConfig(
            retrieval=retrieval or self.retrieval_config(),
            model=gen.model,
            thinking_level=gen.thinking_level,
            min_rerank_score=d.min_rerank_score,
        )
        if overrides:
            cfg = cfg.with_(**overrides)
        return Answerer(self.retriever, self.llm, self.pricing, cfg)
