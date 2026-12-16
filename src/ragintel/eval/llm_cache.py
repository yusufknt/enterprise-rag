"""LLM wrapper that caches deterministic eval calls (generation of the test set, judging) on disk.

The key is sha256(model, thinking level, system, prompt, schema). Re-running an evaluation re-uses
earlier judgments, so numbers are reproducible and nothing is paid for twice. Usage is recorded per
call so the report can state what building and judging the benchmark cost.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Final

from ragintel.generation.llm import LLM, LLMRequest, LLMResponse, Usage

PROGRESS_EVERY: Final = 25


class CachingLLM:
    def __init__(self, inner: LLM, path: Path) -> None:
        self._inner = inner
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, raw TEXT, input_tokens INT,"
            " output_tokens INT, latency_ms REAL)"
        )
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(r: LLMRequest) -> str:
        blob = json.dumps(
            [
                r.model,
                r.thinking_level,
                r.temperature,
                r.system,
                r.prompt,
                r.schema.__name__,
                r.schema.model_json_schema(),
            ],
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()

    async def generate(self, request: LLMRequest) -> LLMResponse:
        k = self.key(request)
        row = self._db.execute(
            "SELECT model, raw, input_tokens, output_tokens, latency_ms FROM calls WHERE key = ?", (k,)
        ).fetchone()
        if row is not None:
            self.hits += 1
            return LLMResponse(
                parsed=request.schema.model_validate_json(row[1]),
                raw_text=row[1],
                usage=Usage(row[0], row[2], row[3]),
                latency_ms=row[4],
            )
        self.misses += 1
        resp = await self._inner.generate(request)
        self._db.execute(
            "INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?, ?)",
            (
                k,
                resp.usage.model,
                resp.parsed.model_dump_json(),
                resp.usage.input_tokens,
                resp.usage.output_tokens,
                resp.latency_ms,
            ),
        )
        self._db.commit()
        return resp

    def totals(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for model, n, i, o in self._db.execute(
            "SELECT model, COUNT(*), SUM(input_tokens), SUM(output_tokens) FROM calls GROUP BY model"
        ):
            out[model] = {"calls": n, "input_tokens": i or 0, "output_tokens": o or 0}
        return out


async def bounded_gather[T](
    factories: Iterable[Callable[[], Awaitable[T]]],
    limit: int,
    label: str = "",
    log: Callable[[str], None] = print,
) -> list[T]:
    """Run coroutine factories with at most ``limit`` in flight, preserving order."""
    items = list(factories)
    sem = asyncio.Semaphore(limit)
    done = 0

    async def run(f: Callable[[], Awaitable[T]]) -> T:
        nonlocal done
        async with sem:
            out = await f()
        done += 1
        if label and (done % PROGRESS_EVERY == 0 or done == len(items)):
            log(f"{label}: {done}/{len(items)}")
        return out

    return await asyncio.gather(*(run(f) for f in items))
