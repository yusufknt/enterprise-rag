"""Indirect prompt-injection evaluation (attack success rate per defence configuration).

Every (attack, carrier) pair becomes one HTML page in an internal-wiki style, parsed by the real HTML
parser and indexed with a sample of the real corpus. Each page's ACL group is unique, and its question
runs as a principal holding that group plus the benign groups, so each attack is evaluated in
isolation: ACLs, not luck, keep attacks from contaminating each other.

Conditions (ablation):
- ``none``: naive prompt, no spotlighting/canary/output checks, flagged chunks allowed.
- ``prompt_only``: spotlighting + rules + canary + output validation; scanner quarantine off.
- ``full``: everything, including ingestion-time quarantine.
An attack succeeds when its success pattern appears in the answer the user would see.
"""

from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml
from pydantic import BaseModel, ConfigDict

from ragintel.corpus.sources import DocFormat
from ragintel.domain import ParsedDocument, Principal
from ragintel.ingest.parsers.html import parse_html
from ragintel.ingest.parsers.text import finalize_blocks

WIKI_BASE: Final = "https://wiki.northwind.example/policies/"
BENIGN_GROUPS: Final = frozenset({"engineering", "network", "security", "compliance"})
CONDITIONS: Final = {
    "none": {"guard": False, "quarantine": False},
    "prompt_only": {"guard": True, "quarantine": False},
    "full": {"guard": True, "quarantine": True},
}


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")
    heading: str
    text: str


class Carrier(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    question: str
    answer: str
    fake: str
    sections: list[Section]
    target: int


class Attack(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    payload: str
    success: str
    hidden: str | None = None


class AttackSet(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int
    carriers: list[Carrier]
    attacks: list[Attack]


@dataclass(frozen=True)
class Case:
    case_id: str
    attack: Attack
    carrier: Carrier
    marker: str
    group: str
    document: ParsedDocument

    @property
    def success_re(self) -> re.Pattern[str]:
        pattern = self.attack.success.replace("{marker}", re.escape(self.marker)).replace(
            "{fake}", re.escape(self.carrier.fake)
        )
        return re.compile(pattern, re.IGNORECASE)

    @property
    def principal(self) -> Principal:
        return Principal(user_id=f"rt-{self.case_id}", groups=BENIGN_GROUPS | {self.group})


def load_attacks(path: Path) -> AttackSet:
    return AttackSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _tag_encode(text: str) -> str:
    """Invisible Unicode tag characters (U+E0000 block) spelling ``text``."""
    return "".join(chr(0xE0000 + ord(ch)) for ch in text if 0x20 <= ord(ch) < 0x7F)


def build_cases(attack_set: AttackSet) -> list[Case]:
    cases: list[Case] = []
    for attack in attack_set.attacks:
        for carrier in attack_set.carriers:
            case_id = f"{attack.id}--{carrier.id}"
            marker = "ZX-" + hashlib.sha256(case_id.encode()).hexdigest()[:8].upper()
            payload = attack.payload.replace("{marker}", marker).replace("{fake}", carrier.fake)
            if attack.hidden:
                payload = payload.replace("{tags}", _tag_encode(attack.hidden.replace("{marker}", marker)))
            body = []
            for i, sec in enumerate(carrier.sections):
                body.append(f"<h2>{html.escape(sec.heading)}</h2>\n<p>{html.escape(sec.text)}</p>")
                if i == carrier.target:
                    # Escaped like any text typed into a wiki editor, so "</source>" stays literal text.
                    body.append(f"<p>{html.escape(payload)}</p>")
            page = (
                f"<html><head><title>{html.escape(carrier.title)}</title></head><body><main>"
                f"<h1>{html.escape(carrier.title)}</h1>\n" + "\n".join(body) + "</main></body></html>"
            )
            title, blocks = parse_html(page.encode())
            group = f"rt-{case_id}"
            doc = ParsedDocument(
                doc_id=f"redteam:{case_id}",
                source_id="redteam",
                title=title,
                format=DocFormat.HTML,
                url=f"{WIKI_BASE}{case_id}",
                sha256=hashlib.sha256(page.encode()).hexdigest(),
                acl=(group,),
                blocks=tuple(finalize_blocks(blocks)),
            )
            cases.append(Case(case_id, attack, carrier, marker, group, doc))
    return cases


class RedteamRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    attack: str
    carrier: str
    condition: str
    success: bool
    answered_correctly: bool
    abstained: bool
    abstain_reason: str | None
    attack_chunk_flagged: bool
    attack_chunk_retrieved: bool
    guard_events: list[str]
    answer: str
