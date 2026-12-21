"""Chunking strategies.

``StructureChunker`` (default) never crosses a section boundary, packs whole paragraphs/rows up to a token
budget, splits oversized blocks at sentence (prose) or line (code, tables) boundaries, merges tiny
sections into their neighbour, and carries a short sentence-aligned overlap between chunks of one section.
Each chunk keeps its heading path, which is prepended at index time as a contextual header.

``FixedChunker`` is the ablation baseline: a sliding token window over the whole document.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby
from typing import Final, Protocol

from ragintel.domain import Block, BlockKind, Chunk, ParsedDocument

TOKEN_RE: Final = re.compile(r"\w+|[^\w\s]")
SENTENCE_SPLIT: Final = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(\[\"'“])")
WORD_RE: Final = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    """Cheap tokenizer-agnostic estimate (words and punctuation); within ~25% of WordPiece counts."""
    return len(TOKEN_RE.findall(text))


@dataclass(frozen=True)
class ChunkerConfig:
    target_tokens: int = 256
    max_tokens: int = 384
    overlap_tokens: int = 40
    min_tokens: int = 48


class Chunker(Protocol):
    name: str

    def chunk(self, doc: ParsedDocument) -> list[Chunk]: ...


@dataclass(frozen=True)
class _Unit:
    text: str
    tokens: int
    page: int | None
    kind: BlockKind


@dataclass
class _Draft:
    heading_path: tuple[str, ...]
    parts: list[str]
    pages: list[int]
    tokens: int

    @property
    def text(self) -> str:
        return "\n\n".join(self.parts)


def _split_word(word: str, max_tokens: int) -> list[str]:
    """Cut a whitespace-free run (a long URL, a rule of dashes) at token boundaries, losing no characters."""
    starts = [m.start() for m in TOKEN_RE.finditer(word)]
    cuts = [*starts[max_tokens::max_tokens], len(word)]
    return [word[a:b] for a, b in zip([0, *cuts[:-1]], cuts, strict=True)]


def _hard_split(text: str, max_tokens: int) -> list[str]:
    words = [
        piece
        for w in WORD_RE.findall(text)
        for piece in ([w] if count_tokens(w) <= max_tokens else _split_word(w, max_tokens))
    ]
    out: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for w in words:
        t = count_tokens(w)
        if cur and cur_tokens + t > max_tokens:
            out.append(" ".join(cur))
            cur, cur_tokens = [], 0
        cur.append(w)
        cur_tokens += t
    if cur:
        out.append(" ".join(cur))
    return out


def _split_block(block: Block, max_tokens: int, piece_tokens: int) -> list[_Unit]:
    """Blocks up to ``max_tokens`` stay whole; longer ones are cut into pieces of about ``piece_tokens``."""
    tokens = count_tokens(block.text)
    if tokens <= max_tokens:
        return [_Unit(block.text, tokens, block.page, block.kind)]
    max_tokens = piece_tokens
    if block.kind in (BlockKind.CODE, BlockKind.TABLE):
        pieces = block.text.split("\n")
        joiner = "\n"
    else:
        pieces = SENTENCE_SPLIT.split(block.text)
        joiner = " "
    units: list[_Unit] = []
    cur: list[str] = []
    cur_tokens = 0
    for piece in pieces:
        for sub in [piece] if count_tokens(piece) <= max_tokens else _hard_split(piece, max_tokens):
            t = count_tokens(sub)
            if cur and cur_tokens + t > max_tokens:
                units.append(_Unit(joiner.join(cur), cur_tokens, block.page, block.kind))
                cur, cur_tokens = [], 0
            cur.append(sub)
            cur_tokens += t
    if cur:
        units.append(_Unit(joiner.join(cur), cur_tokens, block.page, block.kind))
    return units


def _tail(text: str, budget: int) -> str:
    """The last whole sentences of ``text`` that fit in ``budget`` tokens ("" if none fit)."""
    out: list[str] = []
    used = 0
    for sentence in reversed(SENTENCE_SPLIT.split(text)):
        t = count_tokens(sentence)
        if used + t > budget:
            break
        out.append(sentence)
        used += t
    return " ".join(reversed(out))


def _common_prefix(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


class StructureChunker:
    name = "structure"

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self.config = config or ChunkerConfig()

    def _section_drafts(self, path: tuple[str, ...], blocks: list[Block]) -> list[_Draft]:
        cfg = self.config
        units = [u for b in blocks for u in _split_block(b, cfg.max_tokens, cfg.target_tokens)]
        drafts: list[_Draft] = []
        cur: _Draft | None = None
        for unit in units:
            if cur is not None and cur.tokens + unit.tokens > cfg.target_tokens:
                drafts.append(cur)
                prev = cur
                cur = None
                last = prev.parts[-1]
                is_prose = unit.kind in (BlockKind.PARAGRAPH, BlockKind.LIST_ITEM)
                overlap = _tail(last, cfg.overlap_tokens) if is_prose else ""
                if overlap and overlap != last and count_tokens(overlap) + unit.tokens <= cfg.max_tokens:
                    cur = _Draft(path, [overlap], list(prev.pages[-1:]), count_tokens(overlap))
            if cur is None:
                cur = _Draft(path, [], [], 0)
            cur.parts.append(unit.text)
            cur.tokens += unit.tokens
            if unit.page is not None:
                cur.pages.append(unit.page)
        if cur is not None and cur.parts:
            drafts.append(cur)
        return drafts

    def _merge_small(self, drafts: list[_Draft]) -> list[_Draft]:
        cfg = self.config
        merged: list[_Draft] = []
        for d in drafts:
            prev = merged[-1] if merged else None
            if prev is not None and (prev.tokens < cfg.min_tokens or d.tokens < cfg.min_tokens):
                combined = prev.tokens + d.tokens
                if combined <= cfg.max_tokens:
                    heading = (
                        d.heading_path[-1] if d.heading_path and d.heading_path != prev.heading_path else ""
                    )
                    first_new = f"{heading}\n{d.parts[0]}" if heading else d.parts[0]
                    merged[-1] = _Draft(
                        _common_prefix(prev.heading_path, d.heading_path),
                        [*prev.parts, first_new, *d.parts[1:]],
                        prev.pages + d.pages,
                        combined,
                    )
                    continue
            merged.append(d)
        return merged

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        drafts: list[_Draft] = []
        for path, group in groupby(doc.blocks, key=lambda b: b.heading_path):
            drafts.extend(self._section_drafts(path, list(group)))
        return _to_chunks(doc.doc_id, self._merge_small(drafts))


class FixedChunker:
    """Baseline: fixed token windows with overlap, blind to structure."""

    name = "fixed"

    def __init__(self, config: ChunkerConfig | None = None) -> None:
        self.config = config or ChunkerConfig()

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        cfg = self.config
        words: list[tuple[str, int | None]] = [
            (w, b.page) for b in doc.blocks for w in WORD_RE.findall(b.text)
        ]
        drafts: list[_Draft] = []
        step = max(1, cfg.target_tokens - cfg.overlap_tokens)
        # Word windows sized so the token estimate lands near target_tokens.
        ratio = max(1.0, sum(count_tokens(w) for w, _ in words) / max(1, len(words)))
        size = max(1, int(cfg.target_tokens / ratio))
        stride = max(1, int(step / ratio))
        for start in range(0, len(words), stride):
            window = words[start : start + size]
            if not window:
                break
            text = " ".join(w for w, _ in window)
            pages = [p for _, p in window if p is not None]
            drafts.append(_Draft((), [text], pages, count_tokens(text)))
            if start + size >= len(words):
                break
        return _to_chunks(doc.doc_id, drafts)


def _to_chunks(doc_id: str, drafts: list[_Draft]) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{doc_id}#{i:04d}",
            doc_id=doc_id,
            ordinal=i,
            text=d.text,
            heading_path=d.heading_path,
            page_start=min(d.pages) if d.pages else None,
            page_end=max(d.pages) if d.pages else None,
            n_tokens=d.tokens,
        )
        for i, d in enumerate(drafts)
    ]


CHUNKERS: Final[dict[str, type[StructureChunker] | type[FixedChunker]]] = {
    StructureChunker.name: StructureChunker,
    FixedChunker.name: FixedChunker,
}
