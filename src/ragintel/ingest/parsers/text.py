"""Text helpers shared by the parsers."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Final

from ragintel.domain import Block

_WS: Final = re.compile(r"\s+")
# Sections whose content is navigation or bibliography rather than prose. Matched on any heading level.
_NOISE_HEADING: Final = re.compile(
    r"^(appendix\s+[a-z0-9]+[.:]?\s*)?(\d+(\.\d+)*\.?\s*)?"
    r"((normative|informative)\s+)?(references|bibliography|authors?'?\s+addresses?|index|"
    r"table\s+of\s+contents|contents|list\s+of\s+(figures|tables)|acknowledge?ments|contributors)$",
    re.IGNORECASE,
)


_ZERO_WIDTH: Final = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\u2061\u2062\u2063\u2064\ufeff\u00ad"))


def clean_text(text: str) -> str:
    """Remove invisible formatting characters (zero-width space/joiners, BOM, soft hyphen)."""
    return text.translate(_ZERO_WIDTH)


def normalize_ws(text: str) -> str:
    return _WS.sub(" ", text.replace("\xa0", " ")).strip()


def is_noise_heading(heading: str) -> bool:
    return bool(_NOISE_HEADING.match(heading.strip()))


def finalize_blocks(blocks: Iterable[Block]) -> list[Block]:
    """Strip invisible characters and drop navigation/bibliography sections."""
    out: list[Block] = []
    for b in blocks:
        if any(is_noise_heading(h) for h in b.heading_path):
            continue
        text = clean_text(b.text)
        if text.strip():
            out.append(b if text == b.text else b.model_copy(update={"text": text}))
    return out
