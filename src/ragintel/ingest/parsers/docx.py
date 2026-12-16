"""DOCX -> heading-aware blocks.

Walks the body in document order so paragraphs and tables stay interleaved as the author wrote them.
Headings come from paragraph styles ("Title", "Heading N") or an explicit outline level.
Merged table cells repeat in python-docx, so consecutive duplicate cells are collapsed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import docx
from docx.document import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from ragintel.domain import Block, BlockKind
from ragintel.ingest.parsers.text import normalize_ws

HEADING_STYLE: Final = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)
LIST_STYLE: Final = re.compile(r"list", re.IGNORECASE)
TITLE_LEVEL: Final = 0


def _heading_level(p: Paragraph) -> int | None:
    name = (p.style.name if p.style is not None else "") or ""
    if name.lower() == "title":
        return TITLE_LEVEL
    if m := HEADING_STYLE.match(name):
        return int(m.group(1))
    ppr = p._p.pPr
    if ppr is not None:
        lvl = ppr.find(qn("w:outlineLvl"))
        if lvl is not None:
            return int(lvl.get(qn("w:val"))) + 1
    return None


def _table_rows(table: Table) -> list[str]:
    rows: list[str] = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = normalize_ws(cell.text)
            if text and (not cells or cells[-1] != text):
                cells.append(text)
        if cells:
            rows.append(" | ".join(cells))
    return rows


def parse_docx(path: Path) -> tuple[str, list[Block]]:
    document: DocxDocument = docx.Document(str(path))
    title = normalize_ws(document.core_properties.title or "")
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []

    def heading_path() -> tuple[str, ...]:
        return tuple(t for _, t in stack)

    for element in document.element.body.iterchildren():
        if element.tag == qn("w:p"):
            para = Paragraph(element, document)
            text = normalize_ws(para.text)
            if not text:
                continue
            level = _heading_level(para)
            if level is not None:
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, text))
                continue
            style = (para.style.name if para.style is not None else "") or ""
            kind = BlockKind.LIST_ITEM if LIST_STYLE.search(style) else BlockKind.PARAGRAPH
            blocks.append(Block(text=text, heading_path=heading_path(), kind=kind))
        elif element.tag == qn("w:tbl"):
            rows = _table_rows(Table(element, document))
            if rows:
                blocks.append(Block(text="\n".join(rows), heading_path=heading_path(), kind=BlockKind.TABLE))
    return title, blocks
