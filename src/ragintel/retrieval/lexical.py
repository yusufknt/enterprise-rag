"""Query text -> safe FTS5 MATCH expression.

User text is never passed to FTS5 as syntax: it is reduced to word terms, each double-quoted, joined
with OR. That removes FTS query-language injection (``NEAR``, column filters, unbalanced quotes) and
makes BM25 behave like a classic bag-of-words baseline.
"""

from __future__ import annotations

import re
from typing import Final

TERM_RE: Final = re.compile(r"[A-Za-z0-9_]+")
MAX_TERMS: Final = 48
# fmt: off
STOPWORDS: Final = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "do", "does", "did", "for",
    "from", "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "my", "not", "of", "on", "or",
    "our", "should", "so", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "to", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "about", "any", "all", "also", "been", "being", "between",
    "both", "each", "has", "have", "having", "he", "her", "his", "more", "most", "must", "no", "nor",
    "only", "other", "over", "same", "she", "some", "such", "too", "under", "until", "up", "very",
})
# fmt: on


def tokenize_terms(text: str) -> list[str]:
    return [t for t in (m.lower() for m in TERM_RE.findall(text)) if t not in STOPWORDS]


def fts_query(text: str) -> str | None:
    """An OR-of-quoted-terms MATCH expression, or None when the text has no searchable terms."""
    seen: dict[str, None] = {}
    for term in tokenize_terms(text):
        seen.setdefault(term, None)
        if len(seen) >= MAX_TERMS:
            break
    if not seen:
        return None
    return " OR ".join(f'"{t}"' for t in seen)
