"""Build the evaluation question set from the indexed corpus.

Answerable questions
  1. Sample chunks stratified by source (quota per source), at most a few per document, skipping short
     or mostly non-prose chunks. Seeded, so the sample is reproducible.
  2. The judge-tier model writes one question per chunk plus a reference answer and a verbatim evidence
     quote. Half the chunks ask for a *paraphrased* question that avoids the passage's distinctive
     words, so the set does not favour lexical retrieval.
  3. Automatic filters: the evidence must occur in the chunk (grounding), the question must be
     standalone (no "this document"/"the passage"), reasonably sized and not a near-duplicate.
  4. A separate critic call scores standalone clarity, answerability and answer correctness (1-5);
     anything under 4 is dropped.

Unanswerable questions are written to be on-topic but not covered; they are only kept after the qrels
step finds no pooled passage that answers them (see ``qrels.py``).
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import partial
from typing import Final

from pydantic import BaseModel, ConfigDict, Field

from ragintel.domain import StoredChunk
from ragintel.eval.dataset import EvalQuestion, QType, Review, Split, Style
from ragintel.eval.llm_cache import bounded_gather
from ragintel.generation.llm import LLM, LLMError, LLMRequest
from ragintel.index.store import IndexStore

MIN_CHUNK_TOKENS: Final = 110
MIN_ALPHA_RATIO: Final = 0.55
GROUNDING_MIN_RATIO: Final = 0.85
DUPLICATE_RATIO: Final = 0.85
MIN_QUESTION_WORDS: Final = 6
MAX_QUESTION_WORDS: Final = 45
CRITIC_MIN: Final = 4
CONCURRENCY: Final = 16
BANNED: Final = re.compile(
    r"\b(the|this|that|above|given|provided) "
    r"(passage|text|excerpt|section|document|snippet|paragraph|table)\b"
    r"|\baccording to the\b(?! (rfc|nist|python|fedramp))",
    re.IGNORECASE,
)
_NORM: Final = re.compile(r"[^a-z0-9]+")

GEN_SYSTEM: Final = """You write evaluation questions for an enterprise document search assistant.
Employees ask questions without seeing any document, so every question must make sense on its own."""

GEN_PROMPT: Final = """Document: {title}
Section: {section}

Passage:
\"\"\"
{text}
\"\"\"

Write ONE question an employee might realistically ask, whose complete answer is contained in this passage.

Requirements:
- Standalone: name the specific subject (the protocol, RFC, Python module/function, NIST publication, \
FedRAMP template, control id...) so it is unambiguous without the passage. Never say "the passage", \
"this document", "this section" or similar.
- Specific, with one clear answer; not yes/no; not answerable by general knowledge alone.
- {style_rule}
- answer: 1-3 sentences, fully supported by the passage.
- evidence: one short span (at most 40 words) copied EXACTLY, character for character, from the passage, \
that supports the answer.
- qtype: factoid | procedural | definition | reasoning.
- If the passage is boilerplate, a fragment, a table of placeholders, or otherwise unsuitable for a good \
question, set suitable=false (other fields may be empty)."""

STYLE_RULES: Final = {
    Style.NATURAL: "Phrase it the way a colleague would naturally ask it.",
    Style.PARAPHRASED: (
        "Paraphrase: avoid reusing the passage's distinctive words and phrases where natural synonyms "
        "exist (keep proper names and identifiers as they are)."
    ),
}

CRITIC_PROMPT: Final = """You are reviewing an evaluation item for a document question-answering benchmark.

Document: {title}
Section: {section}
Passage:
\"\"\"
{text}
\"\"\"

Question: {question}
Reference answer: {answer}

Score each from 1 (bad) to 5 (excellent):
- standalone: the question is clear and unambiguous to someone who has NOT seen the passage.
- answerable: the passage alone fully answers the question.
- correct: the reference answer is correct and complete according to the passage.
Give a one-sentence note on the main weakness (or "ok")."""

UNANSWERABLE_PROMPT: Final = """Document: {title}
Section: {section}
Passage (for topic only):
\"\"\"
{text}
\"\"\"

Write ONE question an employee might plausibly ask a search assistant over a collection of {collection}, \
on the same subject as this passage, but which this kind of documentation does NOT answer. Kind to use: \
{kind}.
- Standalone and specific; never refer to "the passage" or "this document".
- It must sound like a genuine question, not a trick."""

UNANSWERABLE_KINDS: Final = {
    "false_premise": "it asks about a feature, parameter, control, or section that does not exist "
    "(invent a plausible-sounding but non-existent one)",
    "out_of_scope": "it asks for organisation-specific or operational information no public standard "
    "contains (our internal deadlines, our vendor's pricing, who approved something, our ticket numbers)",
    "missing_detail": "it asks for a precise detail that the topic plausibly has but the documentation "
    "does not state (an exact number, date, or benchmark result)",
}

COLLECTIONS: Final = {
    "python-docs": "Python documentation",
    "ietf-rfc": "IETF RFCs",
    "nist-sp800": "NIST security publications",
    "fedramp": "FedRAMP compliance templates",
}


class GeneratedQ(BaseModel):
    model_config = ConfigDict(extra="forbid")
    suitable: bool
    question: str
    answer: str
    evidence: str
    qtype: QType = Field(description="factoid | procedural | definition | reasoning")


class CriticScores(BaseModel):
    model_config = ConfigDict(extra="forbid")
    standalone: int = Field(ge=1, le=5)
    answerable: int = Field(ge=1, le=5)
    correct: int = Field(ge=1, le=5)
    note: str


class UnanswerableQ(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str


def _norm(text: str) -> str:
    return _NORM.sub(" ", text.lower()).strip()


def evidence_grounded(evidence: str, passage: str) -> bool:
    """The evidence span appears in the passage (exactly after normalization, or >=85% as one block)."""
    ev, pa = _norm(evidence), _norm(passage)
    if not ev:
        return False
    if ev in pa:
        return True
    m = SequenceMatcher(None, pa, ev, autojunk=False).find_longest_match(0, len(pa), 0, len(ev))
    return m.size / len(ev) >= GROUNDING_MIN_RATIO


def _alpha_ratio(text: str) -> float:
    return sum(ch.isalpha() for ch in text) / max(1, len(text))


def sample_chunks(
    store: IndexStore, quotas: dict[str, int], seed: int, max_per_doc: int = 2
) -> list[StoredChunk]:
    rng = random.Random(seed)
    by_source_doc: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for row, _cid, doc_id, n_tokens, source_id in store.iter_chunks():
        if n_tokens >= MIN_CHUNK_TOKENS and source_id in quotas:
            by_source_doc[source_id][doc_id].append(row)
    chosen: list[int] = []
    for source_id, quota in quotas.items():
        docs = by_source_doc[source_id]
        doc_ids = sorted(docs)
        rng.shuffle(doc_ids)
        for rows in docs.values():
            rng.shuffle(rows)
        per_doc = max(max_per_doc, -(-quota // max(1, len(doc_ids))) * 2)
        picked: list[int] = []
        # Round-robin over documents, so the sample spreads across the source.
        for turn in range(per_doc):
            for d in doc_ids:
                if len(picked) >= quota * 2:  # oversample: filters will drop some
                    break
                if turn < len(docs[d]):
                    picked.append(docs[d][turn])
        chosen.extend(picked)
    return [s for s in store.get(chosen) if _alpha_ratio(s.chunk.text) >= MIN_ALPHA_RATIO]


@dataclass
class GenStats:
    sampled: int = 0
    unsuitable: int = 0
    ungrounded: int = 0
    banned_phrase: int = 0
    bad_length: int = 0
    duplicate: int = 0
    critic_rejected: int = 0
    llm_errors: int = 0
    kept: int = 0


def _section(s: StoredChunk) -> str:
    return " > ".join(s.chunk.heading_path) or "-"


async def generate_answerable(
    llm: LLM, chunks: list[StoredChunk], quotas: dict[str, int], model: str, seed: int
) -> tuple[list[EvalQuestion], GenStats]:
    rng = random.Random(seed)
    stats = GenStats(sampled=len(chunks))
    styles = [Style.NATURAL if rng.random() < 0.5 else Style.PARAPHRASED for _ in chunks]

    async def gen(s: StoredChunk, style: Style) -> GeneratedQ | None:
        req = LLMRequest(
            system=GEN_SYSTEM,
            prompt=GEN_PROMPT.format(
                title=s.doc_title, section=_section(s), text=s.chunk.text, style_rule=STYLE_RULES[style]
            ),
            model=model,
            schema=GeneratedQ,
            thinking_level="low",
            temperature=0.0,
        )
        try:
            out = (await llm.generate(req)).parsed
        except LLMError:
            stats.llm_errors += 1
            return None
        assert isinstance(out, GeneratedQ)
        return out

    drafts = await bounded_gather(
        [partial(gen, s, st) for s, st in zip(chunks, styles, strict=True)], CONCURRENCY, "generate"
    )

    candidates: list[tuple[StoredChunk, Style, GeneratedQ]] = []
    for s, style, g in zip(chunks, styles, drafts, strict=True):
        if g is None:
            continue
        if not g.suitable or not g.question.strip():
            stats.unsuitable += 1
        elif not evidence_grounded(g.evidence, s.chunk.text):
            stats.ungrounded += 1
        elif BANNED.search(g.question):
            stats.banned_phrase += 1
        elif not MIN_QUESTION_WORDS <= len(g.question.split()) <= MAX_QUESTION_WORDS:
            stats.bad_length += 1
        else:
            candidates.append((s, style, g))

    async def critic(s: StoredChunk, g: GeneratedQ) -> CriticScores | None:
        req = LLMRequest(
            system="You are a strict reviewer of evaluation data.",
            prompt=CRITIC_PROMPT.format(
                title=s.doc_title,
                section=_section(s),
                text=s.chunk.text,
                question=g.question,
                answer=g.answer,
            ),
            model=model,
            schema=CriticScores,
            thinking_level="medium",
            temperature=0.0,
        )
        try:
            out = (await llm.generate(req)).parsed
        except LLMError:
            stats.llm_errors += 1
            return None
        assert isinstance(out, CriticScores)
        return out

    reviews = await bounded_gather([partial(critic, s, g) for s, _, g in candidates], CONCURRENCY, "critic")

    kept: dict[str, list[EvalQuestion]] = defaultdict(list)
    seen: list[str] = []
    for (s, style, g), r in zip(candidates, reviews, strict=True):
        if r is None:
            continue
        if min(r.standalone, r.answerable, r.correct) < CRITIC_MIN:
            stats.critic_rejected += 1
            continue
        nq = _norm(g.question)
        if any(SequenceMatcher(None, nq, o).ratio() >= DUPLICATE_RATIO for o in seen):
            stats.duplicate += 1
            continue
        if len(kept[s.source_id]) >= quotas[s.source_id]:
            continue
        seen.append(nq)
        kept[s.source_id].append(
            EvalQuestion(
                qid="",
                question=g.question.strip(),
                answerable=True,
                qtype=g.qtype,
                style=style,
                split=Split.TEST,
                source_id=s.source_id,
                reference_answer=g.answer.strip(),
                evidence=g.evidence.strip(),
                source_chunk_id=s.chunk.chunk_id,
                source_doc_id=s.chunk.doc_id,
                review=Review(
                    grounding_check=True, critic_scores=r.model_dump(exclude={"note"}), critic_notes=r.note
                ),
            )
        )
    questions = [q for src in quotas for q in kept[src]]
    stats.kept = len(questions)
    return questions, stats


async def generate_unanswerable(
    llm: LLM, chunks: list[StoredChunk], per_source: int, model: str, seed: int
) -> list[EvalQuestion]:
    rng = random.Random(seed + 1)
    kinds = list(UNANSWERABLE_KINDS)
    by_source: dict[str, list[StoredChunk]] = defaultdict(list)
    for s in chunks:
        by_source[s.source_id].append(s)
    plan: list[tuple[StoredChunk, str]] = []
    for _source, items in sorted(by_source.items()):
        picks = rng.sample(items, min(len(items), per_source))
        plan.extend((s, kinds[i % len(kinds)]) for i, s in enumerate(picks))

    async def gen(s: StoredChunk, kind: str) -> UnanswerableQ | None:
        req = LLMRequest(
            system=GEN_SYSTEM,
            prompt=UNANSWERABLE_PROMPT.format(
                title=s.doc_title,
                section=_section(s),
                text=s.chunk.text,
                collection=COLLECTIONS.get(s.source_id, "documents"),
                kind=UNANSWERABLE_KINDS[kind],
            ),
            model=model,
            schema=UnanswerableQ,
            thinking_level="low",
            temperature=0.0,
        )
        try:
            out = (await llm.generate(req)).parsed
        except LLMError:
            return None
        assert isinstance(out, UnanswerableQ)
        return out

    outs = await bounded_gather([partial(gen, s, k) for s, k in plan], CONCURRENCY, "unanswerable")
    questions: list[EvalQuestion] = []
    for (s, kind), out in zip(plan, outs, strict=True):
        if out is None or BANNED.search(out.question):
            continue
        questions.append(
            EvalQuestion(
                qid="",
                question=out.question.strip(),
                answerable=False,
                qtype=QType.UNANSWERABLE,
                style=Style.NATURAL,
                split=Split.TEST,
                source_id=s.source_id,
                unanswerable_kind=kind,
                source_doc_id=s.chunk.doc_id,
            )
        )
    return questions


def assign_ids_and_splits(
    questions: list[EvalQuestion], dev_fraction: float, seed: int
) -> list[EvalQuestion]:
    """Stable ids; dev/test split stratified by (source, answerable)."""
    rng = random.Random(seed + 2)
    groups: dict[tuple[str, bool], list[EvalQuestion]] = defaultdict(list)
    for q in questions:
        groups[(q.source_id, q.answerable)].append(q)
    out: list[EvalQuestion] = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda q: (q.source_chunk_id or "", q.question))
        rng.shuffle(items)
        n_dev = round(len(items) * dev_fraction)
        for i, q in enumerate(items):
            out.append(q.model_copy(update={"split": Split.DEV if i < n_dev else Split.TEST}))
    out.sort(key=lambda q: (q.source_id, not q.answerable, q.source_chunk_id or "", q.question))
    return [q.model_copy(update={"qid": f"q{i:04d}"}) for i, q in enumerate(out, start=1)]
