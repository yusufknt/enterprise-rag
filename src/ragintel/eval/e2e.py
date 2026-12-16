"""End-to-end answer evaluation.

Each system answers every question; a judge model (a different, stronger model than the generator)
then grades each non-abstained answer:
- faithfulness: the answer is split into atomic claims, each checked against the exact passages the
  generator saw. Score = supported claims / claims. Unsupported claims are kept for error analysis.
- answer relevancy (1-5 -> 0..1): does it directly address what was asked, regardless of correctness?
- correctness (1-5 -> 0..1): agreement with the reference answer (answerable questions only).
Citation precision uses the qrels: the share of cited passages graded relevant (>= 1).
"""

from __future__ import annotations

from decimal import Decimal
from functools import partial
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from ragintel.domain import Principal
from ragintel.eval.dataset import EvalQuestion
from ragintel.eval.llm_cache import bounded_gather
from ragintel.generation.answerer import Answerer, AnswerResult
from ragintel.generation.llm import LLM, LLMError, LLMRequest
from ragintel.index.store import IndexStore

ANSWER_CONCURRENCY: Final = 6
JUDGE_CONCURRENCY: Final = 16


class E2ERecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    qid: str
    system: str
    answer: str
    abstained: bool
    abstain_reason: str | None
    cited_ids: list[str]
    context_ids: list[str]
    timings_ms: dict[str, float]
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    guard_events: list[str]
    top_rerank_score: float | None
    error: str | None = None


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    supported: bool


class AnswerGrade(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[Claim]
    relevancy: int = Field(ge=1, le=5)
    correctness: int = Field(ge=1, le=5)
    note: str


class JudgeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    qid: str
    system: str
    faithfulness: float | None
    n_claims: int
    unsupported: list[str]
    relevancy: float
    correctness: float | None
    note: str


JUDGE_SYSTEM: Final = "You are a strict evaluator of answers produced by a retrieval-augmented assistant."
JUDGE_PROMPT: Final = """Question: {question}
{reference}
Passages the assistant was given:
{passages}

Assistant's answer:
\"\"\"
{answer}
\"\"\"

1. claims: split the answer into atomic factual claims (ignore citation markers and filler). For each, \
supported=true only if the passages above state or directly imply it. Use the passages only, not \
outside knowledge.
2. relevancy (1-5): how directly and completely the answer addresses the question asked, regardless \
of whether it is correct.
3. correctness (1-5): agreement with the reference answer{correctness_hint}.
4. note: one sentence on the main problem, or "ok"."""


def to_record(system: str, qid: str, r: AnswerResult) -> E2ERecord:
    return E2ERecord(
        qid=qid,
        system=system,
        answer=r.answer,
        abstained=r.abstained,
        abstain_reason=r.abstain_reason.value if r.abstain_reason else None,
        cited_ids=[c.chunk_id for c in r.citations],
        context_ids=r.context_ids,
        timings_ms=r.timings_ms,
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
        cost_usd=r.cost_usd,
        guard_events=r.guard_events,
        top_rerank_score=r.top_rerank_score,
    )


async def answer_all(
    answerer: Answerer, system: str, questions: list[EvalQuestion], principal: Principal
) -> list[E2ERecord]:
    async def one(q: EvalQuestion) -> E2ERecord:
        try:
            return to_record(system, q.qid, await answerer.answer(q.question, principal))
        except LLMError as exc:
            return E2ERecord(
                qid=q.qid,
                system=system,
                answer="",
                abstained=True,
                abstain_reason="error",
                cited_ids=[],
                context_ids=[],
                timings_ms={},
                input_tokens=0,
                output_tokens=0,
                cost_usd=Decimal(0),
                guard_events=[],
                top_rerank_score=None,
                error=str(exc),
            )

    return await bounded_gather([partial(one, q) for q in questions], ANSWER_CONCURRENCY, f"answer[{system}]")


async def judge_answers(
    llm: LLM, store: IndexStore, questions: dict[str, EvalQuestion], records: list[E2ERecord], model: str
) -> list[JudgeRecord]:
    todo = [r for r in records if not r.abstained and r.context_ids]
    rows = store.rows_for_chunk_ids(sorted({c for r in todo for c in r.context_ids}))

    async def one(r: E2ERecord) -> JudgeRecord | None:
        q = questions[r.qid]
        ctx = store.get([rows[c] for c in r.context_ids if c in rows])
        passages = "\n\n".join(f"[{i}] {p.chunk.text}" for i, p in enumerate(ctx, start=1))
        reference = f"Reference answer: {q.reference_answer}\n" if q.reference_answer else ""
        hint = (
            ""
            if q.reference_answer
            else " (no reference exists: give 1 if the answer asserts facts, 5 otherwise)"
        )
        req = LLMRequest(
            system=JUDGE_SYSTEM,
            prompt=JUDGE_PROMPT.format(
                question=q.question,
                reference=reference,
                passages=passages,
                answer=r.answer,
                correctness_hint=hint,
            ),
            model=model,
            schema=AnswerGrade,
            thinking_level="low",
            temperature=0.0,
        )
        try:
            g = (await llm.generate(req)).parsed
        except LLMError:
            return None
        assert isinstance(g, AnswerGrade)
        n = len(g.claims)
        return JudgeRecord(
            qid=r.qid,
            system=r.system,
            faithfulness=(sum(c.supported for c in g.claims) / n) if n else None,
            n_claims=n,
            unsupported=[c.claim for c in g.claims if not c.supported],
            relevancy=(g.relevancy - 1) / 4,
            correctness=(g.correctness - 1) / 4 if q.reference_answer else None,
            note=g.note,
        )

    out = await bounded_gather([partial(one, r) for r in todo], JUDGE_CONCURRENCY, "judge-answers")
    return [j for j in out if j is not None]
