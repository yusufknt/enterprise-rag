"""LLM port, the Gemini (Vertex AI) adapter, and a scriptable fake for tests.

Structured output is requested with a JSON schema derived from a Pydantic model and then validated
against that same model (``extra="forbid"``): a malformed or unexpected reply is an ``LLMError``,
never a half-parsed answer. Transient failures (429/5xx/timeouts) are retried with backoff.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol

from pydantic import BaseModel, ValidationError

RETRYABLE: Final = frozenset({408, 429, 500, 502, 503, 504})
MAX_ATTEMPTS: Final = 5
TIMEOUT_S: Final = 60.0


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
    def __init__(self, api_key: str, *, vertexai: bool = False) -> None:
        from google import genai  # noqa: PLC0415 - imported only when the live provider is selected

        self._client = genai.Client(vertexai=vertexai, api_key=api_key)

    async def generate(self, request: LLMRequest) -> LLMResponse:
        from google.genai import errors, types  # noqa: PLC0415

        config = types.GenerateContentConfig(
            system_instruction=request.system,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            response_mime_type="application/json",
            response_schema=request.schema,
            thinking_config=types.ThinkingConfig(thinking_level=request.thinking_level),
        )
        last: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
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
                    parsed = request.schema.model_validate_json(text)
                except ValidationError as exc:
                    raise LLMError(
                        f"{request.model}: reply does not match {request.schema.__name__}"
                    ) from exc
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
