"""Core value types shared across ingestion, retrieval, generation and evaluation."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from ragintel.corpus.sources import DocFormat


class BlockKind(StrEnum):
    PARAGRAPH = "paragraph"
    CODE = "code"
    TABLE = "table"
    LIST_ITEM = "list_item"


class Block(BaseModel):
    """A unit of text in reading order, as emitted by a parser."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    text: str
    heading_path: tuple[str, ...] = ()
    page: int | None = None
    kind: BlockKind = BlockKind.PARAGRAPH


class ParsedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    doc_id: str
    source_id: str
    title: str
    format: DocFormat
    url: str
    sha256: str
    acl: tuple[str, ...]
    blocks: tuple[Block, ...]


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    heading_path: tuple[str, ...]
    page_start: int | None
    page_end: int | None
    n_tokens: int
    injection_flags: tuple[str, ...] = ()

    def context_header(self, doc_title: str) -> str:
        """Title and section path, prepended to the text that gets embedded and indexed."""
        parts = [doc_title, *self.heading_path]
        return " > ".join(p for p in parts if p)


class Principal(BaseModel):
    """An authenticated caller. Retrieval only ever sees chunks whose document shares a group."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    user_id: str
    groups: frozenset[str] = Field(min_length=1)


class StoredChunk(BaseModel):
    """A chunk joined with the document fields retrieval and citation need."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    row: int
    chunk: Chunk
    doc_title: str
    source_id: str
    url: str
    acl: tuple[str, ...]

    @property
    def indexed_text(self) -> str:
        return f"{self.chunk.context_header(self.doc_title)}\n\n{self.chunk.text}"


class RetrievedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stored: StoredChunk
    score: float
    scores: dict[str, float] = {}

    @property
    def chunk_id(self) -> str:
        return self.stored.chunk.chunk_id
