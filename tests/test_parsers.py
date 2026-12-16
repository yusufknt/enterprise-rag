from __future__ import annotations

from pathlib import Path

from ragintel.corpus.sources import DocFormat
from ragintel.domain import BlockKind
from ragintel.ingest.parsers import parse_file
from ragintel.ingest.parsers.html import parse_html
from ragintel.ingest.parsers.text import clean_text, is_noise_heading
from tests.conftest import ASYNCIO_HTML, HTTP_HTML, PDF_OUTLINE, PDF_PAGES, _write_docx
from tests.pdf_factory import make_pdf


def test_html_builds_heading_paths_and_api_signatures() -> None:
    title, blocks = parse_html(ASYNCIO_HTML.encode())
    assert title == "asyncio tasks"
    paths = {b.heading_path for b in blocks}
    assert ("Coroutines and tasks", "Creating tasks", "asyncio.create_task(coro, *, name=None)") in paths
    sig_block = next(b for b in blocks if b.heading_path[-1].startswith("asyncio.create_task"))
    assert sig_block.text.startswith("Wrap the coroutine")


def test_html_drops_navigation_and_headerlinks() -> None:
    _, blocks = parse_html(ASYNCIO_HTML.encode())
    text = " ".join(b.text for b in blocks) + " ".join(h for b in blocks for h in b.heading_path)
    assert "Navigation noise" not in text
    assert "¶" not in text


def test_html_keeps_code_verbatim_and_tables_as_rows() -> None:
    _, blocks = parse_html(ASYNCIO_HTML.encode())
    code = next(b for b in blocks if b.kind is BlockKind.CODE)
    assert "async with asyncio.timeout(10):\n    await" in code.text
    _, blocks = parse_html(HTTP_HTML.encode())
    table = next(b for b in blocks if b.kind is BlockKind.TABLE)
    assert table.text.splitlines() == ["Directive | Meaning", "no-store | do not store"]


def test_parse_file_drops_reference_sections(tmp_path: Path) -> None:
    p = tmp_path / "a.html"
    p.write_text(ASYNCIO_HTML)
    _, blocks = parse_file(p, DocFormat.HTML)
    assert not any("Bibliography" in b.text for b in blocks)


def test_noise_headings() -> None:
    for h in [
        "References",
        "8. Normative References",
        "Authors' Addresses",
        "Index",
        "Acknowledgements",
        "Appendix B. References",
        "Table of Contents",
    ]:
        assert is_noise_heading(h), h
    for h in ["Reference monitor", "4. Indexing strategy", "Contents of the request"]:
        assert not is_noise_heading(h), h


def test_clean_text_removes_zero_width_characters() -> None:
    assert clean_text("ig\u200bnore\u2060 prev\ufeffious") == "ignore previous"


def test_pdf_outline_sections_pages_and_running_headers(tmp_path: Path) -> None:
    p = tmp_path / "x.pdf"
    p.write_bytes(make_pdf(PDF_PAGES, PDF_OUTLINE))
    _, blocks = parse_file(p, DocFormat.PDF)
    texts = [b.text for b in blocks]
    assert not any("ACME SP 1" in t for t in texts), "running header must be removed"
    assert not any(t.strip().isdigit() for t in texts), "page numbers must be removed"
    prep = next(b for b in blocks if b.text.startswith("Organizations should"))
    assert prep.heading_path == ("1. Preparation",)
    assert prep.page == 2
    # Soft-wrapped line joined into one paragraph.
    assert "before an incident occurs" in prep.text
    contain = next(b for b in blocks if b.text.startswith("Containment limits"))
    assert contain.heading_path == ("3. Containment",)


def test_docx_headings_paragraphs_and_tables(tmp_path: Path) -> None:
    p = tmp_path / "x.docx"
    _write_docx(p)
    title, blocks = parse_file(p, DocFormat.DOCX)
    assert title == "Access Control Standard"
    pw = next(b for b in blocks if b.text.startswith("Passwords must"))
    assert pw.heading_path == ("Access Control Standard", "Password requirements")
    table = next(b for b in blocks if b.kind is BlockKind.TABLE)
    assert table.text.splitlines() == ["Role | Review cadence", "Administrator | Quarterly"]
    mfa = next(b for b in blocks if "MFA" in b.text)
    assert mfa.heading_path[-1] == "Multi-factor authentication"
