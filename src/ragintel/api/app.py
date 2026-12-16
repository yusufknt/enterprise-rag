"""HTTP API.

- ``POST /v1/query``: cited answer (or abstention) for the authenticated caller.
- ``POST /v1/search``: retrieval only, for debugging relevance.
- ``GET /v1/documents``: documents the caller may read.
- ``GET /healthz``: liveness and index metadata.

Authentication is a bearer API key mapped to a principal (config/users.yaml, keys stored hashed and
compared in constant time). The principal's groups come only from that mapping, never from the request
body, so a caller cannot widen their own access.
"""

# No `from __future__ import annotations`: FastAPI must resolve the local `principal` dependency.
import hashlib
import hmac
from pathlib import Path
from typing import Annotated, Final

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from ragintel.config import Settings, load_users
from ragintel.container import Container
from ragintel.domain import Principal
from ragintel.generation.answerer import AnswerResult

MAX_QUESTION_CHARS: Final = 2000
UI_PATH: Final = Path(__file__).with_name("ui.html")

bearer = HTTPBearer(auto_error=False)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    k: int = Field(default=5, ge=1, le=50)


class SearchHitOut(BaseModel):
    chunk_id: str
    title: str
    section: str
    url: str
    score: float
    scores: dict[str, float]
    text: str


class KeyRing:
    def __init__(self, settings: Settings) -> None:
        self._users = [
            (bytes.fromhex(u.key_sha256), Principal(user_id=u.user_id, groups=frozenset(u.groups)))
            for u in load_users(settings).users
        ]

    def resolve(self, api_key: str) -> Principal | None:
        digest = hashlib.sha256(api_key.encode()).digest()
        found: Principal | None = None
        for stored, principal in self._users:  # no early exit: constant time over the key list
            if hmac.compare_digest(stored, digest):
                found = principal
        return found


def create_app(container: Container | None = None) -> FastAPI:
    c = container or Container()
    keys = KeyRing(c.settings)
    app = FastAPI(title="Enterprise RAG Intelligence", version="0.1.0")

    def principal(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> Principal:
        found = keys.resolve(creds.credentials) if creds else None
        if found is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or missing API key")
        return found

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        meta = c.store.meta()
        return {
            "status": "ok",
            "chunks": c.store.n_chunks,
            "embedding_model": meta.get("embedding_model"),
            "chunker": meta.get("chunker"),
            "built_at": meta.get("built_at"),
        }

    @app.get("/", response_class=HTMLResponse)
    def ui() -> str:
        return UI_PATH.read_text(encoding="utf-8")

    @app.get("/v1/me")
    def me(p: Annotated[Principal, Depends(principal)]) -> dict[str, object]:
        return {"user_id": p.user_id, "groups": sorted(p.groups)}

    @app.post("/v1/query")
    async def query(body: QueryRequest, p: Annotated[Principal, Depends(principal)]) -> AnswerResult:
        return await c.answerer().answer(body.question, p)

    @app.post("/v1/search")
    async def search(body: SearchRequest, p: Annotated[Principal, Depends(principal)]) -> list[SearchHitOut]:
        cfg = c.retrieval_config().with_(top_k=body.k)
        result = await run_in_threadpool(c.retriever.search, body.query, p, cfg)
        return [
            SearchHitOut(
                chunk_id=h.chunk_id,
                title=h.stored.doc_title,
                section=" > ".join(h.stored.chunk.heading_path),
                url=h.stored.url,
                score=h.score,
                scores=h.scores,
                text=h.stored.chunk.text,
            )
            for h in result.hits
        ]

    @app.get("/v1/documents")
    def documents(p: Annotated[Principal, Depends(principal)]) -> list[dict[str, str]]:
        return [
            {"doc_id": d, "title": t, "source_id": s, "url": u} for d, t, s, u in c.store.documents(p.groups)
        ]

    @app.middleware("http")
    async def no_store(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    return app


__all__ = ["create_app"]
