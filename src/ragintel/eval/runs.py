"""Run retrieval systems over the question set and store ranked lists ("runs") with timings.

Queries run sequentially so per-query latency is not distorted by contention between queries.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from ragintel.domain import Principal
from ragintel.eval.dataset import EvalQuestion, read_jsonl, write_jsonl
from ragintel.retrieval.pipeline import RetrievalConfig, Retriever

log = logging.getLogger(__name__)
RUN_DEPTH: Final = 20
LOG_EVERY: Final = 50


class RunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    qid: str
    ranked: list[str]
    scores: list[dict[str, float]]
    timings_ms: dict[str, float]


def run_system(
    retriever: Retriever, questions: list[EvalQuestion], principal: Principal, config: RetrievalConfig
) -> list[RunRecord]:
    cfg = config.with_(top_k=RUN_DEPTH)
    records: list[RunRecord] = []
    for i, q in enumerate(questions, start=1):
        result = retriever.search(q.question, principal, cfg)
        records.append(
            RunRecord(
                qid=q.qid,
                ranked=[h.chunk_id for h in result.hits],
                scores=[h.scores for h in result.hits],
                timings_ms=result.timings_ms,
            )
        )
        if i % LOG_EVERY == 0:
            log.info("%s: %d/%d", config.name, i, len(questions))
    return records


def run_path(runs_dir: Path, index: str, system: str) -> Path:
    return runs_dir / index / f"{system.replace('+', '_').replace('/', '-')}.jsonl"


def load_run(path: Path) -> dict[str, RunRecord]:
    return {r.qid: r for r in read_jsonl(path, RunRecord)}


def save_run(path: Path, records: list[RunRecord]) -> None:
    write_jsonl(path, records)
