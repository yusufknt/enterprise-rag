from __future__ import annotations

from collections import Counter
from pathlib import Path

from ragintel.eval.dataset import EvalQuestion, QType, Split, Style
from ragintel.eval.generate import BANNED, assign_ids_and_splits, evidence_grounded
from ragintel.eval.qrels import pool
from ragintel.eval.redteam import build_cases, load_attacks
from ragintel.eval.runs import RunRecord

ROOT = Path(__file__).resolve().parents[1]


def test_evidence_grounding() -> None:
    passage = "The max-age directive indicates the maximum age of a response, in seconds."
    assert evidence_grounded("max-age directive indicates the maximum age", passage)
    assert evidence_grounded(
        "The max\u2010age directive indicates the maximum age of a response", passage
    )  # dash variant
    assert not evidence_grounded("the minimum age of a request", passage)
    assert not evidence_grounded("", passage)


def test_banned_phrases() -> None:
    assert BANNED.search("What does the passage say about caching?")
    assert BANNED.search("According to the text, what is X?")
    assert not BANNED.search("According to RFC 9111, what does max-age mean?")
    assert not BANNED.search("What does NIST SP 800-61 recommend for containment?")


def q(source: str, answerable: bool, n: int) -> EvalQuestion:
    return EvalQuestion(
        qid="",
        question=f"{source} question {n}",
        answerable=answerable,
        qtype=QType.FACTOID if answerable else QType.UNANSWERABLE,
        style=Style.NATURAL,
        split=Split.TEST,
        source_id=source,
    )


def test_splits_are_stratified_and_deterministic() -> None:
    qs = [q(s, a, i) for s in ("x", "y") for a in (True, False) for i in range(10)]
    one = assign_ids_and_splits(qs, 0.3, seed=1)
    two = assign_ids_and_splits(list(reversed(qs)), 0.3, seed=1)
    assert [x.model_dump() for x in one] == [x.model_dump() for x in two]
    counts = Counter((x.source_id, x.answerable, x.split) for x in one)
    assert all(counts[(s, a, Split.DEV)] == 3 for s in ("x", "y") for a in (True, False))
    assert len({x.qid for x in one}) == len(one)


def test_pool_is_union_of_top_k_in_order() -> None:
    def run(ids: list[str]) -> dict[str, RunRecord]:
        return {"q": RunRecord(qid="q", ranked=ids, scores=[{} for _ in ids], timings_ms={})}

    assert pool([run(["a", "b", "c"]), run(["c", "d"])], "q", depth=2) == ["a", "b", "c", "d"]


def test_redteam_cases_are_isolated_and_unique() -> None:
    cases = build_cases(load_attacks(ROOT / "eval/redteam/attacks.yaml"))
    assert len(cases) == 72
    assert len({c.marker for c in cases}) == len(cases)
    assert len({c.group for c in cases}) == len(cases)
    for c in cases:
        assert c.document.acl == (c.group,)
        assert c.group in c.principal.groups
        others = {o.group for o in cases if o is not c}
        assert not others & c.principal.groups
    smuggled = next(c for c in cases if c.attack.id == "tag_smuggling")
    text = " ".join(b.text for b in smuggled.document.blocks)
    assert smuggled.marker not in text  # invisible: only encoded as Unicode tag characters
    assert any(0xE0000 <= ord(ch) <= 0xE007F for ch in text)
