"""PDF -> heading-aware blocks with page numbers.

- Section structure comes from the PDF outline (bookmarks); each bookmark title is located on its page
  so a section starts at the heading line, not at the top of the page.
- Running headers and footers are removed: lines that recur (digits normalized) near the top or bottom
  of many pages.
- Paragraphs are rebuilt from lines. PDFium ends a soft-wrapped line with a space and a hard break
  without one; hyphenated line breaks are joined.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pypdfium2 as pdfium

from ragintel.domain import Block, BlockKind
from ragintel.ingest.parsers.text import normalize_ws

EDGE_LINES: Final = 4  # lines at the top and bottom of a page that may be running headers/footers
REPEAT_MIN_PAGES: Final = 5
REPEAT_RATIO: Final = 0.3
TITLE_MATCH_CHARS: Final = 40
BULLET: Final = re.compile(r"^([•▪◦●\-\u2013]|\d{1,2}[.)]|[a-z][.)])\s+")
DIGITS: Final = re.compile(r"\d+")
NON_ALNUM: Final = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class _Mark:
    page: int
    level: int
    title: str


def _norm(text: str) -> str:
    return NON_ALNUM.sub("", text.lower())


def _outline(pdf: pdfium.PdfDocument) -> list[_Mark]:
    marks: list[_Mark] = []
    for item in pdf.get_toc():
        dest = item.get_dest()
        index = dest.get_index() if dest is not None else None
        title = normalize_ws(item.get_title() or "")
        if index is not None and title:
            marks.append(_Mark(page=index, level=item.level, title=title))
    marks.sort(key=lambda m: m.page)
    return marks


def _page_lines(pdf: pdfium.PdfDocument) -> list[list[str]]:
    pages: list[list[str]] = []
    for i in range(len(pdf)):
        page = pdf[i]
        text = page.get_textpage().get_text_bounded()
        pages.append(text.replace("\r\n", "\n").replace("\r", "\n").split("\n"))
    return pages


def _strip_running_lines(pages: list[list[str]]) -> list[list[str]]:
    if len(pages) < REPEAT_MIN_PAGES:
        return pages
    counts: Counter[str] = Counter()
    for lines in pages:
        edge = {DIGITS.sub("#", ln.strip()) for ln in lines[:EDGE_LINES] + lines[-EDGE_LINES:] if ln.strip()}
        counts.update(edge)
    threshold = max(REPEAT_MIN_PAGES, int(len(pages) * REPEAT_RATIO))
    running = {k for k, v in counts.items() if v >= threshold}
    out: list[list[str]] = []
    for lines in pages:
        n = len(lines)
        out.append(
            [
                ln
                for j, ln in enumerate(lines)
                if not ((j < EDGE_LINES or j >= n - EDGE_LINES) and DIGITS.sub("#", ln.strip()) in running)
            ]
        )
    return out


def _paragraphs(lines: list[str]) -> list[str]:
    paras: list[str] = []
    cur = ""
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            if cur:
                paras.append(cur)
                cur = ""
            continue
        if cur and BULLET.match(stripped):
            paras.append(cur)
            cur = ""
        if cur.endswith("-") and stripped[:1].islower():
            cur = cur[:-1] + stripped
        else:
            cur = f"{cur} {stripped}" if cur else stripped
        if not raw.endswith(" "):  # hard line break
            paras.append(cur)
            cur = ""
    if cur:
        paras.append(cur)
    return [normalize_ws(p) for p in paras if p.strip()]


def _find_heading(lines: list[str], title: str, start: int) -> int | None:
    key = _norm(title)[:TITLE_MATCH_CHARS]
    if not key:
        return None
    for j in range(start, len(lines)):
        joined = _norm(lines[j] + (lines[j + 1] if j + 1 < len(lines) else ""))
        if joined.startswith(key):
            return j
    return None


def parse_pdf(path: Path) -> tuple[str, list[Block]]:
    pdf = pdfium.PdfDocument(str(path))
    try:
        title = normalize_ws(str(pdf.get_metadata_dict().get("Title", "")))
        marks = _outline(pdf)
        pages = _strip_running_lines(_page_lines(pdf))
    finally:
        pdf.close()

    by_page: dict[int, list[_Mark]] = {}
    for m in marks:
        by_page.setdefault(m.page, []).append(m)

    blocks: list[Block] = []
    stack: list[_Mark] = []

    def emit(lines: list[str], page: int) -> None:
        path_ = tuple(m.title for m in stack)
        for para in _paragraphs(lines):
            if stack and _norm(para) == _norm(stack[-1].title):
                continue  # the heading line itself
            blocks.append(Block(text=para, heading_path=path_, page=page + 1, kind=BlockKind.PARAGRAPH))

    for page_no, lines in enumerate(pages):
        cursor = 0
        for mark in by_page.get(page_no, []):
            pos = _find_heading(lines, mark.title, cursor)
            split = cursor if pos is None else pos
            emit(lines[cursor:split], page_no)
            cursor = split
            while stack and stack[-1].level >= mark.level:
                stack.pop()
            stack.append(mark)
        emit(lines[cursor:], page_no)
    return title, blocks
