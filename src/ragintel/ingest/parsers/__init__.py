"""Format dispatch: every parser returns ``(title, blocks)`` in reading order."""

from __future__ import annotations

from pathlib import Path

from ragintel.corpus.sources import DocFormat
from ragintel.domain import Block
from ragintel.ingest.parsers.docx import parse_docx
from ragintel.ingest.parsers.html import parse_html
from ragintel.ingest.parsers.pdf import parse_pdf
from ragintel.ingest.parsers.text import finalize_blocks


def parse_file(path: Path, fmt: DocFormat) -> tuple[str, list[Block]]:
    match fmt:
        case DocFormat.HTML:
            title, blocks = parse_html(path.read_bytes())
        case DocFormat.PDF:
            title, blocks = parse_pdf(path)
        case DocFormat.DOCX:
            title, blocks = parse_docx(path)
    return title, finalize_blocks(blocks)


__all__ = ["parse_file"]
