"""Evaluation data: questions, relevance judgments (qrels) and JSONL I/O."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class QType(StrEnum):
    FACTOID = "factoid"
    PROCEDURAL = "procedural"
    DEFINITION = "definition"
    REASONING = "reasoning"
    UNANSWERABLE = "unanswerable"


class Style(StrEnum):
    NATURAL = "natural"
    PARAPHRASED = "paraphrased"  # deliberately avoids the passage's wording (lexical gap)


class Review(BaseModel):
    """Provenance of a question's quality checks. ``human_verified`` is only ever set by a person."""

    model_config = ConfigDict(extra="forbid")
    grounding_check: bool = False
    critic_scores: dict[str, int] = {}
    critic_notes: str = ""
    human_verified: bool | None = None
    human_notes: str = ""


class EvalQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    qid: str
    question: str
    answerable: bool
    qtype: QType
    style: Style
    split: Split
    source_id: str
    reference_answer: str | None = None
    evidence: str | None = None
    source_chunk_id: str | None = None
    source_doc_id: str | None = None
    unanswerable_kind: str | None = None
    review: Review = Review()


class Qrel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    qid: str
    chunk_id: str
    grade: int  # 0 not relevant, 1 partially relevant, 2 answers the question
    by: str  # "construction" or the judge model id


def read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(i.model_dump_json() + "\n" for i in items), encoding="utf-8")
    tmp.replace(path)


def qrels_by_qid(qrels: Iterable[Qrel]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for q in qrels:
        out.setdefault(q.qid, {})[q.chunk_id] = q.grade
    return out
