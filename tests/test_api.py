from __future__ import annotations

from functools import cached_property
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragintel.api.app import create_app
from ragintel.config import RetrievalDefaults, Settings
from ragintel.container import Container
from ragintel.generation.answerer import LLMAnswer
from ragintel.generation.llm import LLM, FakeLLM
from ragintel.index.embedder import Embedder, HashingEmbedder
from ragintel.index.store import IndexStore
from ragintel.retrieval.pipeline import Retriever
from ragintel.retrieval.rerank import OverlapReranker

ROOT = Path(__file__).resolve().parents[1]
OVERLAP_MIN_SCORE = 0.0


class TestContainer(Container):
    __test__ = False

    def __init__(self, store: IndexStore) -> None:
        super().__init__(Settings(config_dir=ROOT / "config", _env_file=None))
        self._store = store

    @cached_property
    def store(self) -> IndexStore:
        return self._store

    @cached_property
    def retrieval_defaults(self) -> RetrievalDefaults:
        # The tuned threshold is on the cross-encoder's scale; OverlapReranker scores lie in [0, 1].
        return super().retrieval_defaults.model_copy(update={"min_rerank_score": OVERLAP_MIN_SCORE})

    @cached_property
    def embedder(self) -> Embedder:
        return HashingEmbedder()

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(self.store, self.embedder, OverlapReranker())

    @cached_property
    def llm(self) -> LLM:
        return FakeLLM(lambda r: LLMAnswer(answerable=True, answer="Use asyncio.create_task [1]."))


@pytest.fixture
def client(store: IndexStore) -> TestClient:
    return TestClient(create_app(TestContainer(store)))


def auth(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer demo-key-{user}"}


def test_requires_a_valid_key(client: TestClient) -> None:
    assert client.post("/v1/query", json={"question": "hello there"}).status_code == 401
    assert client.post("/v1/query", json={"question": "hello"}, headers=auth("mallory")).status_code == 401


def test_groups_come_from_the_key_not_the_request(client: TestClient) -> None:
    assert client.get("/v1/me", headers=auth("alice")).json() == {
        "user_id": "alice",
        "groups": ["engineering"],
    }
    r = client.post(
        "/v1/query", json={"question": "what is create_task", "groups": ["security"]}, headers=auth("alice")
    )
    assert r.status_code == 422  # unknown fields are rejected, so access cannot be widened


def test_query_returns_cited_answer(client: TestClient) -> None:
    r = client.post("/v1/query", json={"question": "how do I create an asyncio task"}, headers=auth("alice"))
    assert r.status_code == 200
    body = r.json()
    assert body["abstained"] is False
    assert body["citations"][0]["title"]
    assert r.headers["cache-control"] == "no-store"


def test_documents_and_search_are_acl_filtered(client: TestClient) -> None:
    docs = client.get("/v1/documents", headers=auth("alice")).json()
    assert {d["source_id"] for d in docs} == {"python-docs", "ietf-rfc"}
    hits = client.post(
        "/v1/search", json={"query": "password incident", "k": 20}, headers=auth("alice")
    ).json()
    assert all(not h["chunk_id"].startswith(("nist:", "policies:", "wiki:")) for h in hits)


def test_health(client: TestClient) -> None:
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0
