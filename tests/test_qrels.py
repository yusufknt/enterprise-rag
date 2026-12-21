from __future__ import annotations

import asyncio
import re
from collections.abc import Iterable, Sequence

from ragintel.domain import Chunk, StoredChunk
from ragintel.eval.dataset import EvalQuestion, QType, Split, Style
from ragintel.eval.qrels import Grade, Grades, judge_pools
from ragintel.generation.llm import FakeLLM, LLMRequest

_ID = re.compile(r"^\[(\d+)\]", re.M)


class _Store:
    """The two IndexStore calls judge_pools makes, over in-memory chunks."""

    def __init__(self, n: int) -> None:
        self.chunks = [
            StoredChunk(
                row=i,
                chunk=Chunk(
                    chunk_id=f"c{i}",
                    doc_id="d",
                    ordinal=i,
                    text=f"passage {i}",
                    heading_path=(),
                    page_start=None,
                    page_end=None,
                    n_tokens=2,
                ),
                doc_title="Doc",
                source_id="s",
                url="https://example.test",
                acl=("engineering",),
            )
            for i in range(n)
        ]

    def rows_for_chunk_ids(self, chunk_ids: Sequence[str]) -> dict[str, int]:
        return {c.chunk.chunk_id: c.row for c in self.chunks if c.chunk.chunk_id in chunk_ids}

    def get(self, rows: Iterable[int]) -> list[StoredChunk]:
        return [self.chunks[r] for r in rows]


def _question() -> EvalQuestion:
    return EvalQuestion(
        qid="q1",
        question="What?",
        answerable=False,
        qtype=QType.FACTOID,
        style=Style.NATURAL,
        split=Split.TEST,
        source_id="s",
    )


def _judge(skip_above: int) -> FakeLLM:
    """Grades every passage 1, but drops the last id of any batch larger than ``skip_above``."""

    def respond(req: LLMRequest) -> Grades:
        ids = [int(m) for m in _ID.findall(req.prompt)]
        if len(ids) > skip_above:
            ids = ids[:-1]
        return Grades(grades=[Grade(id=i, grade=1) for i in ids])

    return FakeLLM(respond)


def test_a_failed_batch_is_split_until_every_passage_is_graded() -> None:
    store = _Store(8)
    pools = {"q1": [c.chunk.chunk_id for c in store.chunks]}
    qrels, failed = asyncio.run(judge_pools(_judge(skip_above=2), store, [_question()], pools, "m"))  # type: ignore[arg-type]
    assert failed == 0
    assert sorted(q.chunk_id for q in qrels) == sorted(pools["q1"])


def test_a_passage_the_judge_never_grades_counts_as_failed() -> None:
    store = _Store(4)
    pools = {"q1": [c.chunk.chunk_id for c in store.chunks]}
    qrels, failed = asyncio.run(judge_pools(_judge(skip_above=0), store, [_question()], pools, "m"))  # type: ignore[arg-type]
    assert failed == 4
    assert qrels == []
