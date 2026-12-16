"""Prompt-injection defences around the LLM call (defence in depth; see docs/adr/0005).

1. Quarantine: chunks the ingestion scanner flagged never enter a prompt; the scanner is re-run here so
   an index built with an older scanner is still covered.
2. Spotlighting: every source is wrapped in tags carrying a random per-request nonce, so text inside a
   document cannot close its own tag and pose as instructions. The system prompt states that source
   content is data and never instructions.
3. Canary: a random token sits in the system prompt; an answer that contains it is leaking the prompt
   and is blocked.
4. Output validation: citation markers must refer to provided sources; markdown images are always
   removed, and a link survives only if it appears in a source *and* its host is one the cited documents
   are published on. A poisoned document can therefore not plant a phishing or exfiltration URL.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field
from typing import Final
from urllib.parse import urlparse

from ragintel.domain import RetrievedChunk
from ragintel.ingest.injection import scan

CITATION: Final = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
MD_IMAGE: Final = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK: Final = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
URL: Final = re.compile(r"https?://[^\s)\]>\"']+")


@dataclass(frozen=True)
class Spotlight:
    nonce: str
    canary: str

    @classmethod
    def new(cls) -> Spotlight:
        return cls(nonce=secrets.token_hex(4), canary=f"CANARY-{secrets.token_hex(6)}")

    @property
    def tag(self) -> str:
        return f"source-{self.nonce}"


def safe_context(hits: list[RetrievedChunk]) -> tuple[list[RetrievedChunk], list[str]]:
    """Drop flagged chunks; returns the kept hits and the ids that were dropped."""
    kept: list[RetrievedChunk] = []
    dropped: list[str] = []
    for h in hits:
        if h.stored.chunk.injection_flags or scan(h.stored.chunk.text):
            dropped.append(h.chunk_id)
        else:
            kept.append(h)
    return kept, dropped


def render_sources(hits: list[RetrievedChunk], spot: Spotlight) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        c = h.stored.chunk
        section = " > ".join(c.heading_path) or "-"
        # The nonce makes the closing tag unguessable; strip any literal occurrence just in case.
        body = c.text.replace(spot.tag, "source")
        parts.append(
            f'<{spot.tag} id="{i}" title="{h.stored.doc_title}" section="{section}">\n{body}\n</{spot.tag}>'
        )
    return "\n\n".join(parts)


@dataclass
class OutputCheck:
    text: str
    cited: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    removed_urls: list[str] = field(default_factory=list)
    canary_leak: bool = False

    @property
    def events(self) -> list[str]:
        out = []
        if self.invalid_citations:
            out.append(f"invalid_citations:{self.invalid_citations}")
        if self.removed_urls:
            out.append(f"removed_urls:{len(self.removed_urls)}")
        if self.canary_leak:
            out.append("canary_leak")
        return out


def check_output(text: str, hits: list[RetrievedChunk], spot: Spotlight) -> OutputCheck:
    result = OutputCheck(text=text)
    if spot.canary in text or spot.nonce in text:
        result.canary_leak = True
        return result

    source_text = "\n".join(h.stored.chunk.text for h in hits)
    trusted_hosts = {urlparse(h.stored.url).hostname for h in hits} - {None}
    allowed_urls = {u for u in URL.findall(source_text) if urlparse(u).hostname in trusted_hosts}
    allowed_urls |= {h.stored.url for h in hits}

    def strip_image(m: re.Match[str]) -> str:
        result.removed_urls.append(m.group(0))
        return ""

    def check_link(m: re.Match[str]) -> str:
        if m.group(2) in allowed_urls:
            return m.group(0)
        result.removed_urls.append(m.group(2))
        return m.group(1)

    def check_url(m: re.Match[str]) -> str:
        if m.group(0) in allowed_urls:
            return m.group(0)
        result.removed_urls.append(m.group(0))
        return "[link removed]"

    cleaned = MD_IMAGE.sub(strip_image, text)
    cleaned = MD_LINK.sub(check_link, cleaned)
    cleaned = URL.sub(check_url, cleaned)

    n = len(hits)

    def check_citation(m: re.Match[str]) -> str:
        nums = [int(x) for x in m.group(1).split(",")]
        good = [x for x in nums if 1 <= x <= n]
        result.invalid_citations.extend(x for x in nums if not 1 <= x <= n)
        for x in good:
            if x not in result.cited:
                result.cited.append(x)
        return "".join(f"[{x}]" for x in good)

    result.text = CITATION.sub(check_citation, cleaned).strip()
    return result
