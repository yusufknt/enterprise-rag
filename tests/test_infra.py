from __future__ import annotations

import asyncio
import io
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest

from ragintel.corpus import fetch
from ragintel.corpus.sources import CorpusConfig, DocFormat, RfcRange, Source, ZipSpec
from ragintel.eval.llm_cache import CachingLLM, bounded_gather
from ragintel.generation.answerer import LLMAnswer
from ragintel.generation.llm import FakeLLM, LLMRequest
from ragintel.index.embedder import CachedEmbedder, HashingEmbedder


def test_caching_llm_replays_identical_requests(tmp_path: Path) -> None:
    inner = FakeLLM(lambda r: LLMAnswer(answerable=True, answer="cached [1]"))
    llm = CachingLLM(inner, tmp_path / "c.sqlite")
    req = LLMRequest(system="s", prompt="p", model="m", schema=LLMAnswer)
    a = asyncio.run(llm.generate(req))
    b = asyncio.run(CachingLLM(inner, tmp_path / "c.sqlite").generate(req))  # survives a restart
    assert a.parsed == b.parsed
    assert len(inner.requests) == 1
    asyncio.run(llm.generate(LLMRequest(system="s", prompt="other", model="m", schema=LLMAnswer)))
    assert len(inner.requests) == 2
    assert llm.totals()["m"]["calls"] == 2


def test_bounded_gather_preserves_order_and_limit() -> None:
    running = 0
    peak = 0

    async def job(i: int) -> int:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.001 * (10 - i))
        running -= 1
        return i

    out = asyncio.run(bounded_gather([lambda i=i: job(i) for i in range(10)], limit=3))  # type: ignore[misc]
    assert out == list(range(10))
    assert peak <= 3


def test_cached_embedder_embeds_each_text_once(tmp_path: Path) -> None:
    calls: list[int] = []

    class Counting(HashingEmbedder):
        def embed_documents(self, texts):  # type: ignore[no-untyped-def]
            calls.append(len(texts))
            return super().embed_documents(texts)

    e = CachedEmbedder(Counting(), tmp_path / "e.sqlite")
    first = e.embed_documents(["a b", "c d"])
    second = e.embed_documents(["c d", "a b", "e f"])
    assert calls == [2, 1]
    np.testing.assert_allclose(first[0], second[1])


def test_fetch_zip_applies_include_and_exclude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name in ["top/library/os.html", "top/genindex-A.html", "top/_static/x.js", "top/index.html"]:
            zf.writestr(name, "<html></html>")
    body = buf.getvalue()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    source = Source(
        id="py",
        title="t",
        format=DocFormat.HTML,
        license="l",
        acl=("g",),
        zip=ZipSpec(
            url="https://x.example/d.zip",
            include=("**/*.html", "*.html"),
            exclude=("**/genindex*.html", "genindex*.html", "index.html"),
        ),
    )
    real_client = httpx.Client

    def client(**kw: object) -> httpx.Client:
        return real_client(transport=transport, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr("httpx.Client", client)
    manifest = fetch.fetch_corpus(CorpusConfig(version=1, sources=(source,)), tmp_path)
    assert [e.path for e in manifest.entries] == ["py/library/os.html"]
    assert (tmp_path / "py/library/os.html").exists()


def test_targets_for_each_source_kind() -> None:
    rfc = Source(
        id="r",
        title="t",
        format=DocFormat.HTML,
        license="l",
        acl=("g",),
        rfc_range=RfcRange(first=9000, last=9001),
    )
    assert list(fetch._targets(rfc)) == [
        ("https://www.rfc-editor.org/rfc/rfc9000.html", "rfc9000.html"),
        ("https://www.rfc-editor.org/rfc/rfc9001.html", "rfc9001.html"),
    ]
    urls = Source(
        id="u",
        title="t",
        format=DocFormat.DOCX,
        license="l",
        acl=("g",),
        urls=("https://x.example/a/My%20Doc.docx",),
    )
    assert list(fetch._targets(urls)) == [("https://x.example/a/My%20Doc.docx", "My Doc.docx")]
