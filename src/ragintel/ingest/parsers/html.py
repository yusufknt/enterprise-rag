"""HTML -> heading-aware blocks.

Keeps document structure instead of flattening to text: headings build a heading path, ``<pre>`` stays
verbatim as code, tables become one line per row, and API signatures (``<dl><dt class="sig">``, as in
Sphinx) become sub-headings so each function or class is its own section.
"""

from __future__ import annotations

import re
from typing import Final

from selectolax.lexbor import LexborHTMLParser, LexborNode

from ragintel.domain import Block, BlockKind
from ragintel.ingest.parsers.text import normalize_ws

REMOVE: Final = (
    "script, style, noscript, nav, header, footer, aside, form, button, "
    ".sphinxsidebar, .related, a.headerlink, .pilcrow, #toc, "
    "#external-metadata, #internal-metadata, #status-of-memo, #copyright, .footer"
)
ROOTS: Final = ("[role=main]", "main", "article", "div.body", "body")
HEADINGS: Final = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
CONTAINERS: Final = frozenset(
    {
        "div",
        "section",
        "p",
        "ul",
        "ol",
        "li",
        "dd",
        "dt",
        "blockquote",
        "figure",
        "figcaption",
        "caption",
        "details",
        "summary",
        "center",
        "article",
        "main",
        "aside",
    }
)
BLOCK_SELECTOR: Final = "p, div, section, ul, ol, li, pre, table, dl, h1, h2, h3, h4, h5, h6, blockquote"
TITLE_SUFFIX: Final = re.compile(r"\s+[—|-]\s+[^—|-]*documentation\s*$", re.IGNORECASE)
TEXT_TAG: Final = "-text"


class _Walker:
    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self.stack: list[tuple[int, str]] = []
        self._buf: list[str] = []

    @property
    def path(self) -> tuple[str, ...]:
        return tuple(t for _, t in self.stack)

    def emit(self, text: str, kind: BlockKind) -> None:
        text = text.strip("\n") if kind is BlockKind.CODE else normalize_ws(text)
        if text.strip():
            self.blocks.append(Block(text=text, heading_path=self.path, kind=kind))

    def flush(self) -> None:
        if self._buf:
            self.emit(" ".join(self._buf), BlockKind.PARAGRAPH)
            self._buf.clear()

    def heading(self, level: int, text: str) -> None:
        text = normalize_ws(text)
        if not text:
            return
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, text))

    def walk(self, node: LexborNode) -> None:
        for child in node.iter(include_text=True):
            tag = child.tag
            if tag == TEXT_TAG:
                self._buf.append(child.text(deep=False) or "")
            elif tag in HEADINGS:
                self.flush()
                self.heading(HEADINGS[tag], child.text(deep=True))
            elif tag == "pre":
                self.flush()
                self.emit(child.text(deep=True), BlockKind.CODE)
            elif tag == "table":
                self.flush()
                self.table(child)
            elif tag == "dl":
                self.flush()
                self.definition_list(child)
            elif tag in CONTAINERS:
                self.flush()
                if child.css_first(BLOCK_SELECTOR) is not None:
                    self.walk(child)
                    self.flush()
                else:
                    kind = BlockKind.LIST_ITEM if tag == "li" else BlockKind.PARAGRAPH
                    self.emit(child.text(deep=True, separator=""), kind)
            else:
                self._buf.append(child.text(deep=True, separator=""))
        self.flush()

    def table(self, node: LexborNode) -> None:
        rows: list[str] = []
        for tr in node.css("tr"):
            cells = [normalize_ws(c.text(deep=True, separator=" ")) for c in tr.css("th, td")]
            cells = [c for c in cells if c]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            self.blocks.append(Block(text="\n".join(rows), heading_path=self.path, kind=BlockKind.TABLE))

    def definition_list(self, node: LexborNode) -> None:
        """A ``<dt class="sig">`` (API signature) opens a sub-section for its ``<dd>``."""
        depth = len(self.stack)
        level = (self.stack[-1][0] if self.stack else 0) + 1
        for child in node.iter(include_text=False):
            if child.tag == "dt":
                classes = child.attributes.get("class") or ""
                if "sig" in classes.split():
                    del self.stack[depth:]
                    self.heading(level, child.text(deep=True, separator=""))
                else:
                    self.emit(child.text(deep=True, separator=""), BlockKind.PARAGRAPH)
            elif child.tag == "dd":
                self.walk(child)
        del self.stack[depth:]


def parse_html(raw: bytes) -> tuple[str, list[Block]]:
    tree = LexborHTMLParser(raw.decode("utf-8", errors="replace"))
    title_node = tree.css_first("title")
    title = TITLE_SUFFIX.sub("", normalize_ws(title_node.text())) if title_node else ""
    for node in tree.css(REMOVE):
        node.decompose()
    root = next((n for sel in ROOTS if (n := tree.css_first(sel)) is not None), None)
    if root is None:
        return title, []
    walker = _Walker()
    walker.walk(root)
    return title, walker.blocks
