"""Builds small PDFs with an outline and running headers, without a PDF library."""

from __future__ import annotations


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(
    pages: list[list[str]], outline: list[tuple[str, int]], header: str = "ACME SP 1 | Draft"
) -> bytes:
    """One text line per entry; ``outline`` holds (title, page index) pairs.

    Every page gets ``header`` and a page number, so running-header removal can be tested.
    """
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    n_pages = len(pages)
    catalog = add(b"")  # placeholder, filled at the end
    pages_obj = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids: list[int] = []
    for i, lines in enumerate(pages):
        ops = ["BT", "/F1 11 Tf", "72 750 Td", f"({_esc(header)}) Tj"]
        for line in lines:
            ops += ["0 -16 Td", f"({_esc(line)}) Tj"]
        ops += ["0 -16 Td", f"({i + 1}) Tj", "ET"]
        stream = "\n".join(ops).encode("latin-1")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        page_ids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
                b"/Resources << /Font << /F1 %d 0 R >> >> >>" % (pages_obj, content, font)
            )
        )
    outlines = add(b"")
    item_ids = [add(b"") for _ in outline]
    for j, (title, page) in enumerate(outline):
        links = b""
        if j > 0:
            links += b" /Prev %d 0 R" % item_ids[j - 1]
        if j < len(outline) - 1:
            links += b" /Next %d 0 R" % item_ids[j + 1]
        objects[item_ids[j] - 1] = b"<< /Title (%s) /Parent %d 0 R%s /Dest [%d 0 R /XYZ 0 792 0] >>" % (
            _esc(title).encode("latin-1"),
            outlines,
            links,
            page_ids[page],
        )
    objects[outlines - 1] = b"<< /Type /Outlines /First %d 0 R /Last %d 0 R /Count %d >>" % (
        item_ids[0],
        item_ids[-1],
        len(item_ids),
    )
    kids = b" ".join(b"%d 0 R" % p for p in page_ids)
    objects[pages_obj - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, n_pages)
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R /Outlines %d 0 R >>" % (pages_obj, outlines)

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        xref,
    )
    return bytes(out)
