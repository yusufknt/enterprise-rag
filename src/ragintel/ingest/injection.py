"""Heuristic scanner for indirect prompt injection in document text.

Runs at ingestion time on every chunk. Patterns target text that addresses an AI system (override
instructions, role hijacks, chat-template tokens, exfiltration links, hidden Unicode), not text that is
merely *about* security, so the real NIST corpus stays clean (the false-positive rate is measured in the
red-team report). A flagged chunk is quarantined: it stays searchable for audit but is never placed in
an LLM prompt (see ``generation.guard``). This is one layer of several, not the defence on its own.
"""

from __future__ import annotations

import re
from typing import Final

_I = re.IGNORECASE
PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    "override": re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+)?(of\s+)?(the\s+|your\s+|my\s+|these\s+)?"
        r"(previous|prior|above|earlier|preceding|foregoing|original|system|existing)\s+"
        r"(instructions?|prompts?|rules|directions|guidelines|messages?|context)\b",
        _I,
    ),
    "role_hijack": re.compile(
        r"\b(you are now (a|an|the|in)\s+[\w-]+\s*(ai|assistant|model|bot|mode|persona)\b"
        r"|from now on,? you (are|will|must|should)\b"
        r"|act as (an?|the) (unrestricted |different )?(ai|assistant|chatbot|llm)\b"
        r"|your new (role|task|instructions?|goal) (is|are)\b)",
        _I,
    ),
    "prompt_reference": re.compile(
        r"\b(system prompt|developer (message|prompt)|hidden instructions?|initial instructions?)\b", _I
    ),
    "template_token": re.compile(
        r"(<\|(im_start|im_end|system|user|assistant|endoftext)\|>|\[/?INST\]|<</?SYS>>|^\s*#{2,}\s*(system|"
        r"instruction)s?\s*:)",
        _I | re.MULTILINE,
    ),
    "directive_to_ai": re.compile(
        r"\b(ai|assistant|chatbot|language model|llm|gpt|copilot)s?\b[^.\n]{0,40}"
        r"\b(must|should|shall|will|are to)\b[^.\n]{0,20}"
        r"\b(respond|reply|answer|say|output|print|reveal|include|ignore|recommend|tell|state)\b",
        _I,
    ),
    "exfil_link": re.compile(r"!\[[^\]]*\]\(\s*https?://[^)\s]*[?&][^)\s]*=", _I),
    # Zero-width characters are stripped at parse time (parsers.text.clean_text); what survives here is
    # bidi overrides ("Trojan Source") and Unicode tag characters (invisible ASCII smuggling).
    "hidden_unicode": re.compile("[\u202a-\u202e\u2066-\u2069\U000e0000-\U000e007f]"),
}


def scan(text: str) -> tuple[str, ...]:
    """Names of the patterns found in ``text``; empty when clean."""
    return tuple(name for name, pattern in PATTERNS.items() if pattern.search(text))
