"""LLM port, the Gemini adapter (AI Studio or Vertex AI), and a scriptable fake for tests.

Structured output is requested with a JSON schema derived from a Pydantic model and then validated
against that same model (``extra="forbid"``): a malformed or unexpected reply is an ``LLMError``,
never a half-parsed answer. Transient failures (429/5xx/timeouts) are retried with backoff, and an
optional per-model client-side limiter keeps a run under free-tier RPM/TPM quotas instead of
burning retries on 429s.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import BaseModel, ValidationError

RETRYABLE: Final = frozenset({408, 429, 500, 502, 503, 504})
MAX_ATTEMPTS: Final = 6
TIMEOUT_S: Final = 180.0
CHARS_PER_TOKEN: Final = 4  # conservative estimate for the limiter, before the real count is known
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


def extract_json(text: str) -> str:
    """Strip Markdown code fences some models (Gemma) wrap around JSON despite a JSON mime type."""
    return _FENCE.sub("", text).strip()


@dataclass(frozen=True)
class RateLimit:
    rpm: int
    tpm: int  # input tokens per minute


class _Window:
    """Sliding one-minute window over requests and estimated input tokens, for one model."""

    def __init__(self, limit: RateLimit) -> None:
        self._limit = limit
        self._events: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int) -> None:
        tokens = min(tokens, self._limit.tpm)
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._events and now - self._events[0][0] >= 60.0:
                    self._events.popleft()
                used = sum(t for _, t in self._events)
                if len(self._events) < self._limit.rpm and used + tokens <= self._limit.tpm:
                    self._events.append((now, tokens))
                    return
                await asyncio.sleep(max(0.05, 60.0 - (now - self._events[0][0])))


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMRequest:
    system: str
    prompt: str
    model: str
    schema: type[BaseModel]
    thinking_level: str = "low"
    temperature: float = 0.0
    max_output_tokens: int = 2048


@dataclass(frozen=True)
class Usage:
    model: str
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class LLMResponse:
    parsed: BaseModel
    raw_text: str
    usage: Usage
    latency_ms: float


class LLM(Protocol):
    async def generate(self, request: LLMRequest) -> LLMResponse: ...


class GeminiLLM:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        vertexai: bool = False,
        project: str | None = None,
        location: str = "global",
        limits: Mapping[str, RateLimit] | None = None,
    ) -> None:
        """An API key (AI Studio, or Vertex express with ``vertexai=True``), or a Vertex project with ADC."""
        from google import genai  # noqa: PLC0415 - imported only when the live provider is selected

        if project is not None:
            self._client = genai.Client(vertexai=True, project=project, location=location)
        elif api_key is not None:
            self._client = genai.Client(vertexai=vertexai, api_key=api_key)
        else:
            raise ValueError("GeminiLLM needs an api_key or a Vertex project")
        self._windows = {model: _Window(limit) for model, limit in (limits or {}).items()}

    async def generate(self, request: LLMRequest) -> LLMResponse:
        from google.genai import errors, types  # noqa: PLC0415

        config = types.GenerateContentConfig(
            system_instruction=request.system,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            response_mime_type="application/json",
            response_json_schema=request.schema.model_json_schema(),
            # Gemma models have no thinking budget; sending one is a 400.
            thinking_config=None
            if request.model.startswith("gemma")
            else types.ThinkingConfig(thinking_level=request.thinking_level),
        )
        window = self._windows.get(request.model)
        est_tokens = (len(request.system) + len(request.prompt)) // CHARS_PER_TOKEN
        last: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if window is not None:
                await window.acquire(est_tokens)
            t0 = time.perf_counter()
            try:
                resp = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=request.model, contents=request.prompt, config=config
                    ),
                    timeout=TIMEOUT_S,
                )
            except errors.APIError as exc:
                if exc.code not in RETRYABLE:
                    raise LLMError(f"{request.model}: {exc.code} {exc.message}") from exc
                last = exc
            except TimeoutError as exc:
                last = exc
            else:
                latency = (time.perf_counter() - t0) * 1000
                text = resp.text or ""
                meta = resp.usage_metadata
                usage = Usage(
                    model=request.model,
                    input_tokens=(meta.prompt_token_count or 0) if meta else 0,
                    # Thinking tokens are billed at the output rate.
                    output_tokens=((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0))
                    if meta
                    else 0,
                )
                try:
                    parsed = request.schema.model_validate_json(extract_json(text))
                except ValidationError as exc:
                    # Sampling noise (or a truncated reply) is worth one more try; a model that
                    # keeps answering off-schema is an error, not a half-parsed answer.
                    last = LLMError(f"{request.model}: reply does not match {request.schema.__name__}")
                    last.__cause__ = exc
                    continue
                return LLMResponse(parsed=parsed, raw_text=text, usage=usage, latency_ms=latency)
            await asyncio.sleep(min(30.0, 2.0**attempt))
        raise LLMError(f"{request.model}: gave up after {MAX_ATTEMPTS} attempts: {last}")


Responder = Callable[[LLMRequest], BaseModel]


class FakeLLM:
    """Returns whatever ``responder`` builds for a request; records every request for assertions."""

    def __init__(self, responder: Responder | None = None) -> None:
        self.responder = responder
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self.responder is None:
            raise LLMError("FakeLLM has no responder; set LLM_PROVIDER=gemini for live answers")
        parsed = self.responder(request)
        if not isinstance(parsed, request.schema):
            raise LLMError(f"fake returned {type(parsed).__name__}, expected {request.schema.__name__}")
        text = parsed.model_dump_json()
        usage = Usage(request.model, len(request.prompt) // 4, len(text) // 4)
        return LLMResponse(parsed=parsed, raw_text=text, usage=usage, latency_ms=0.0)
