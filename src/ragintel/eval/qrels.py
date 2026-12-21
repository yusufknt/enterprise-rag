"""Relevance judgments by pooling (TREC style) and LLM grading.

For every question the top ``POOL_DEPTH`` results of every retrieval system are pooled; each pooled
passage is graded 0/1/2 by the judge model, a few passages per call; a batch the judge fails is split
in half and re-judged, down to single passages. The chunk a question was written
from is grade 2 by construction. Passages outside the pool count as non-relevant; the pool depth is
stated in the report. Pooling over all compared systems avoids crediting only the system that built the
labels. Unanswerable questions are graded the same way and *dropped* if any pooled passage answers them.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from ragintel.domain import StoredChunk
from ragintel.eval.dataset import EvalQuestion, Qrel
from ragintel.eval.llm_cache import bounded_gather
from ragintel.eval.runs import RunRecord
from ragintel.generation.llm import LLM, LLMError, LLMRequest
from ragintel.index.store import IndexStore

POOL_DEPTH: Final = 10
# Pools hold at most 31 passages besides the source chunk, so one call grades a whole pool: 509 calls
# instead of ~2,000, which fits a free-tier daily quota. Passages keep their pooled (rank) order.
JUDGE_BATCH: Final = 32
CONCURRENCY: Final = 16
CONSTRUCTION: Final = "construction"

JUDGE_SYSTEM: Final = "You are a careful relevance assessor for a document search benchmark."
JUDGE_PROMPT: Final = """Question: {question}
{reference}
Grade each passage for how well it answers the question:
- 2 = contains the information needed to answer the question (fully or almost fully).
- 1 = partially answers it: contains part of the answer, or a fact directly needed for the answer.
- 0 = does not help answer the question, even if it is on the same topic.
Judge only by the passage text; do not use outside knowledge. Grade every passage id.

{passages}"""


class Grade(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int
    grade: int = Field(ge=0, le=2)


class Grades(BaseModel):
    model_config = ConfigDict(extra="forbid")
    grades: list[Grade]


def pool(runs: Iterable[dict[str, RunRecord]], qid: str, depth: int = POOL_DEPTH) -> list[str]:
    seen: dict[str, None] = {}
    for run in runs:
        rec = run.get(qid)
        if rec is not None:
            for cid in rec.ranked[:depth]:
                seen.setdefault(cid, None)
    return list(seen)


def _render(passages: list[StoredChunk]) -> str:
    return "\n\n".join(
        f"[{i}] ({p.doc_title} > {' > '.join(p.chunk.heading_path) or '-'})\n{p.chunk.text}"
        for i, p in enumerate(passages, start=1)
    )


async def judge_pools(
    llm: LLM,
    store: IndexStore,
    questions: list[EvalQuestion],
    pools: dict[str, list[str]],
    model: str,
) -> tuple[list[Qrel], int]:
    """Grade every pooled passage. Returns (qrels, number of passages the judge failed to grade)."""
    rows = store.rows_for_chunk_ids(sorted({c for p in pools.values() for c in p}))
    jobs: list[tuple[EvalQuestion, list[StoredChunk]]] = []
    for q in questions:
        cids = [c for c in pools.get(q.qid, []) if c != q.source_chunk_id]
        stored = store.get([rows[c] for c in cids if c in rows])
        for i in range(0, len(stored), JUDGE_BATCH):
            jobs.append((q, stored[i : i + JUDGE_BATCH]))

    async def one(q: EvalQuestion, batch: list[StoredChunk]) -> list[Qrel] | None:
        reference = f"Reference answer: {q.reference_answer}\n" if q.reference_answer else ""
        req = LLMRequest(
            system=JUDGE_SYSTEM,
            prompt=JUDGE_PROMPT.format(question=q.question, reference=reference, passages=_render(batch)),
            model=model,
            schema=Grades,
            thinking_level="low",
            temperature=0.0,
        )
        try:
            out = (await llm.generate(req)).parsed
        except LLMError:
            out = None
        if isinstance(out, Grades):
            by_id = {g.id: g.grade for g in out.grades}
            if set(by_id) == set(range(1, len(batch) + 1)):
                return [
                    Qrel(qid=q.qid, chunk_id=p.chunk.chunk_id, grade=by_id[i], by=model)
                    for i, p in enumerate(batch, start=1)
                ]
        # An invalid reply or a skipped id: judge each half on its own, down to single passages.
        if len(batch) == 1:
            return None
        half = len(batch) // 2
        left, right = await one(q, batch[:half]), await one(q, batch[half:])
        return None if left is None or right is None else left + right

    results = await bounded_gather([partial(one, q, b) for q, b in jobs], CONCURRENCY, "judge")
    qrels: list[Qrel] = []
    failed = 0
    for (_, batch), res in zip(jobs, results, strict=True):
        if res is None:
            failed += len(batch)
        else:
            qrels.extend(res)
    for q in questions:
        if q.answerable and q.source_chunk_id:
            qrels.append(Qrel(qid=q.qid, chunk_id=q.source_chunk_id, grade=2, by=CONSTRUCTION))
    return qrels, failed
