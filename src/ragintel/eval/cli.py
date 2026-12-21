"""Evaluation commands. Typical order (see docs/evaluation.md):

ragintel eval generate     # draft questions from the corpus (LLM, cached)
ragintel eval runs         # retrieval runs for every system (structure index)
ragintel eval qrels        # pool + judge relevance; finalize questions.jsonl / qrels.jsonl
ragintel eval runs --index fixed   # runs for the chunking ablation
ragintel eval retrieval    # retrieval metrics with CIs and significance
ragintel eval chunking     # structure-aware vs fixed-size chunking
ragintel eval tune         # abstention threshold on the dev split
ragintel eval e2e          # answers + faithfulness / relevancy / correctness, latency, cost
ragintel eval acl          # access-control leakage
ragintel eval redteam      # prompt-injection attack success rate
ragintel eval report       # eval/REPORT.md from all results
ragintel eval review       # human verification of questions, one by one
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Final

import typer

from ragintel.config import Settings
from ragintel.container import Container
from ragintel.corpus.sources import load_corpus_config
from ragintel.domain import Principal
from ragintel.eval.dataset import EvalQuestion, Qrel, qrels_by_qid, read_jsonl, write_jsonl
from ragintel.eval.llm_cache import CachingLLM
from ragintel.retrieval.pipeline import Mode, RetrievalConfig

eval_app = typer.Typer(no_args_is_help=True, help="Build the test set and run evaluations.")
log = logging.getLogger("ragintel.eval")

SEED: Final = 7
DEV_FRACTION: Final = 0.3
QUOTAS: Final = {"python-docs": 115, "ietf-rfc": 115, "nist-sp800": 115, "fedramp": 70}
UNANSWERABLE_PER_SOURCE: Final = 24
EVAL_USER: Final = Principal(
    user_id="eval", groups=frozenset({"engineering", "network", "security", "compliance"})
)
ALT_RERANKER: Final = "Xenova/ms-marco-MiniLM-L-6-v2"
MAX_JUDGE_FAILURE_RATE: Final = 0.005


def _paths(s: Settings) -> dict[str, Path]:
    d = s.eval_dir
    return {
        "draft": d / "data" / "questions.draft.jsonl",
        "questions": d / "data" / "questions.jsonl",
        "qrels": d / "data" / "qrels.jsonl",
        "runs": d / "runs",
        "results": d / "results",
        "cache": s.data_dir / "cache" / "llm_eval.sqlite",
        "attacks": d / "redteam" / "attacks.yaml",
    }


def _log_setup() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("httpx", "google_genai", "google_genai.models"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")


def _cached_llm(c: Container) -> CachingLLM:
    return CachingLLM(c.llm, _paths(c.settings)["cache"])


def _questions(c: Container, split: str | None = None) -> list[EvalQuestion]:
    qs = read_jsonl(_paths(c.settings)["questions"], EvalQuestion)
    if not qs:
        raise typer.BadParameter(
            "no eval/data/questions.jsonl yet; run `eval generate`, `eval runs`, `eval qrels`"
        )
    return [q for q in qs if split in (None, "all") or q.split.value == split]


def systems(c: Container) -> dict[str, RetrievalConfig]:
    base = c.retrieval_config()
    return {
        "bm25": base.with_(mode=Mode.BM25, rerank=False),
        "dense": base.with_(mode=Mode.DENSE, rerank=False),
        "hybrid": base.with_(mode=Mode.HYBRID, rerank=False),
        "dense+rerank": base.with_(mode=Mode.DENSE, rerank=True),
        "hybrid+rerank": base.with_(mode=Mode.HYBRID, rerank=True),
    }


@eval_app.command()
def generate(seed: int = SEED) -> None:
    """Draft answerable + unanswerable questions from the structure index (LLM; cached)."""
    from ragintel.eval.generate import generate_answerable, generate_unanswerable, sample_chunks  # noqa: PLC0415

    _log_setup()
    c = Container(index_name="structure")
    llm = _cached_llm(c)
    model = c.models.llm.question_writer.model
    chunks = sample_chunks(c.store, QUOTAS, seed)
    log.info("sampled %d candidate chunks", len(chunks))
    answerable, stats = asyncio.run(generate_answerable(llm, chunks, QUOTAS, model, seed))
    unanswerable = asyncio.run(generate_unanswerable(llm, chunks, UNANSWERABLE_PER_SOURCE, model, seed))
    p = _paths(c.settings)
    write_jsonl(p["draft"], answerable + unanswerable)
    _save(
        p["results"] / "generation_stats.json",
        {"answerable": stats.__dict__, "unanswerable_drafted": len(unanswerable), "llm": llm.totals()},
    )
    typer.echo(f"answerable kept {stats.kept} ({stats.__dict__}); unanswerable drafted {len(unanswerable)}")


@eval_app.command()
def runs(
    index: Annotated[str, typer.Option()] = "structure",
    draft: Annotated[bool, typer.Option(help="Run on the draft set (before qrels)")] = False,
    only: Annotated[list[str] | None, typer.Option(help="Systems to run")] = None,
) -> None:
    """Retrieval runs (top 20) for every system; sequential, so latency is per-query."""
    from ragintel.eval.dataset import read_jsonl as rj  # noqa: PLC0415
    from ragintel.eval.runs import run_path, run_system, save_run  # noqa: PLC0415
    from ragintel.retrieval.pipeline import Retriever  # noqa: PLC0415

    _log_setup()
    c = Container(index_name=index)
    p = _paths(c.settings)
    qs = rj(p["draft"], EvalQuestion) if draft else _questions(c)
    if draft:
        qs = [q.model_copy(update={"qid": f"d{i:04d}"}) for i, q in enumerate(qs, start=1)]
    todo = systems(c)
    if index == "structure":
        todo["hybrid+rerank-L6"] = todo["hybrid+rerank"]
    for name, cfg in todo.items():
        if only and name not in only:
            continue
        retriever = c.retriever
        if name.endswith("-L6"):
            retriever = Retriever(c.store, c.embedder, c.reranker_for(ALT_RERANKER), c.retriever.vectors)
        records = run_system(retriever, qs, EVAL_USER, cfg)
        save_run(run_path(p["runs"] / ("draft" if draft else ""), index, name), records)
        typer.echo(f"{index}/{name}: {len(records)} queries")


@eval_app.command()
def qrels() -> None:
    """Pool the draft runs, judge relevance, drop unanswerables that the corpus answers, assign splits."""
    from ragintel.eval.generate import assign_ids_and_splits  # noqa: PLC0415
    from ragintel.eval.qrels import judge_pools, pool  # noqa: PLC0415
    from ragintel.eval.runs import load_run  # noqa: PLC0415

    _log_setup()
    c = Container(index_name="structure")
    p = _paths(c.settings)
    drafts = read_jsonl(p["draft"], EvalQuestion)
    drafts = [q.model_copy(update={"qid": f"d{i:04d}"}) for i, q in enumerate(drafts, start=1)]
    run_files = sorted((p["runs"] / "draft" / "structure").glob("*.jsonl"))
    loaded = [load_run(f) for f in run_files]
    pools = {q.qid: pool(loaded, q.qid) for q in drafts}
    llm = _cached_llm(c)
    judged, failed = asyncio.run(judge_pools(llm, c.store, drafts, pools, c.models.llm.judge.model))
    graded = sum(1 for r in judged if r.by != "construction")
    if failed > MAX_JUDGE_FAILURE_RATE * max(1, failed + graded):
        typer.echo(f"judge failed on {failed} of {failed + graded} passages; nothing written", err=True)
        raise typer.Exit(1)
    by_q = qrels_by_qid(judged)

    kept: list[EvalQuestion] = []
    dropped_unanswerable = 0
    for q in drafts:
        if not q.answerable and any(g >= 2 for g in by_q.get(q.qid, {}).values()):
            dropped_unanswerable += 1
            continue
        kept.append(q)
    final = assign_ids_and_splits(kept, DEV_FRACTION, SEED)
    remap = {(q.question): q.qid for q in final}
    old_to_new = {d.qid: remap[d.question] for d in drafts if d.question in remap}
    out_qrels = [
        Qrel(qid=old_to_new[r.qid], chunk_id=r.chunk_id, grade=r.grade, by=r.by)
        for r in judged
        if r.qid in old_to_new
    ]
    write_jsonl(p["questions"], final)
    write_jsonl(p["qrels"], out_qrels)
    pool_sizes = [len(v) for v in pools.values()]
    _save(
        p["results"] / "qrels_stats.json",
        {
            "questions": len(final),
            "answerable": sum(q.answerable for q in final),
            "unanswerable": sum(not q.answerable for q in final),
            "dropped_unanswerable": dropped_unanswerable,
            "judged_pairs": len(judged),
            "judge_failures": failed,
            "pool_depth": 10,
            "mean_pool_size": sum(pool_sizes) / max(1, len(pool_sizes)),
            "grade_counts": dict(Counter(r.grade for r in judged)),
            "split_counts": dict(Counter(q.split.value for q in final)),
            "llm": llm.totals(),
        },
    )
    typer.echo(
        f"{len(final)} questions; dropped {dropped_unanswerable} answerable 'unanswerables'; "
        f"{len(out_qrels)} qrels; judge failures {failed}"
    )


def _remap_draft_runs(c: Container, index: str) -> None:
    """Draft runs -> final runs (new qids), so retrieval isn't re-run after qrels."""
    from ragintel.eval.runs import load_run, run_path, save_run  # noqa: PLC0415

    p = _paths(c.settings)
    drafts = read_jsonl(p["draft"], EvalQuestion)
    by_text = {q.question: q.qid for q in _questions(c)}
    draft_ids = {f"d{i:04d}": by_text.get(q.question) for i, q in enumerate(drafts, start=1)}
    for f in sorted((p["runs"] / "draft" / index).glob("*.jsonl")):
        run = load_run(f)
        recs = [r.model_copy(update={"qid": draft_ids[r.qid]}) for r in run.values() if draft_ids.get(r.qid)]
        save_run(run_path(p["runs"], index, f.stem.replace("_", "+")), sorted(recs, key=lambda r: r.qid))


@eval_app.command()
def finalize_runs(index: str = "structure") -> None:
    """Copy draft runs to final question ids (after `eval qrels`)."""
    c = Container(index_name=index)
    _remap_draft_runs(c, index)
    typer.echo("ok")


@eval_app.command()
def retrieval(split: str = "test") -> None:
    """Recall@K, Hit@K, MRR@10, nDCG@10 with bootstrap CIs; paired tests vs the best system."""
    from ragintel.eval.metrics import METRICS, bootstrap_ci, paired_randomization_p, per_query, percentile  # noqa: PLC0415
    from ragintel.eval.runs import load_run, run_path  # noqa: PLC0415

    c = Container(index_name="structure")
    p = _paths(c.settings)
    qs = [q for q in _questions(c, split) if q.answerable]
    rel = qrels_by_qid(read_jsonl(p["qrels"], Qrel))
    qrels = {q.qid: rel.get(q.qid, {}) for q in qs}
    names = [*systems(c), "hybrid+rerank-L6"]
    table: dict[str, Any] = {}
    per: dict[str, dict[str, dict[str, float]]] = {}
    for name in names:
        run = load_run(run_path(p["runs"], "structure", name))
        ranked = {qid: r.ranked for qid, r in run.items()}
        per[name] = {m: per_query(ranked, qrels, m) for m in METRICS}
        lat = [run[q].timings_ms.get("total", 0.0) for q in qrels if q in run]
        table[name] = {m: bootstrap_ci([per[name][m][q] for q in qrels]).__dict__ for m in METRICS}
        table[name]["latency_ms"] = {"p50": percentile(lat, 50), "p95": percentile(lat, 95)}
    best = "hybrid+rerank"
    sig = {
        name: {
            m: paired_randomization_p([per[best][m][q] for q in qrels], [per[name][m][q] for q in qrels])
            for m in ("recall@5", "recall@10", "mrr@10", "ndcg@10")
        }
        for name in names
        if name != best
    }
    by_source: dict[str, dict[str, float]] = {}
    for src in sorted({q.source_id for q in qs}):
        ids = [q.qid for q in qs if q.source_id == src]
        by_source[src] = {n: sum(per[n]["ndcg@10"][i] for i in ids) / len(ids) for n in names}
        by_source[src]["n"] = len(ids)
    by_style: dict[str, dict[str, float]] = {}
    for style in sorted({q.style.value for q in qs}):
        ids = [q.qid for q in qs if q.style.value == style]
        by_style[style] = {n: sum(per[n]["recall@10"][i] for i in ids) / len(ids) for n in names}
        by_style[style]["n"] = len(ids)
    _save(
        p["results"] / f"retrieval_{split}.json",
        {
            "split": split,
            "n_questions": len(qs),
            "systems": table,
            "p_values_vs_best": sig,
            "ndcg10_by_source": by_source,
            "recall10_by_style": by_style,
        },
    )
    for name in names:
        row = table[name]
        typer.echo(
            f"{name:18s} R@5 {row['recall@5']['mean']:.3f}  R@10 {row['recall@10']['mean']:.3f}  "
            f"MRR {row['mrr@10']['mean']:.3f}  nDCG {row['ndcg@10']['mean']:.3f}  "
            f"p50 {row['latency_ms']['p50']:.0f}ms"
        )


@eval_app.command()
def chunking(split: str = "test") -> None:
    """Structure-aware vs fixed-size chunking, scored by evidence containment (index-independent)."""
    from ragintel.eval.generate import evidence_grounded  # noqa: PLC0415
    from ragintel.eval.metrics import bootstrap_ci, paired_randomization_p  # noqa: PLC0415
    from ragintel.eval.runs import load_run, run_path  # noqa: PLC0415
    from ragintel.index.store import IndexStore  # noqa: PLC0415

    c = Container(index_name="structure")
    p = _paths(c.settings)
    qs = [q for q in _questions(c, split) if q.answerable and q.evidence]
    out: dict[str, Any] = {"split": split, "n_questions": len(qs), "systems": {}}
    per: dict[str, list[float]] = {}
    for index in ("structure", "fixed"):
        store = IndexStore(c.settings.index_dir(index))
        for system in ("dense", "hybrid+rerank"):
            run = load_run(run_path(p["runs"], index, system))
            for k in (1, 5, 10):
                key = f"{index}/{system}/evidence_hit@{k}"
                vals = []
                for q in qs:
                    rec = run.get(q.qid)
                    rows = store.rows_for_chunk_ids(rec.ranked[:k]) if rec else {}
                    texts = [s.chunk.text for s in store.get(rows.values())]
                    assert q.evidence is not None
                    vals.append(1.0 if any(evidence_grounded(q.evidence, t) for t in texts) else 0.0)
                per[key] = vals
                out["systems"][key] = bootstrap_ci(vals).__dict__
        out[f"{index}_chunks"] = store.n_chunks
    for system in ("dense", "hybrid+rerank"):
        for k in (1, 5, 10):
            a, b = per[f"structure/{system}/evidence_hit@{k}"], per[f"fixed/{system}/evidence_hit@{k}"]
            out["systems"][f"p_value/{system}/evidence_hit@{k}"] = paired_randomization_p(a, b)
    _save(p["results"] / f"chunking_{split}.json", out)
    for k, v in out["systems"].items():
        typer.echo(f"{k:45s} {v if isinstance(v, float) else round(v['mean'], 3)}")


@eval_app.command()
def tune(split: str = "dev", max_false_abstain: float = 0.05) -> None:
    """Pick the abstention threshold on top rerank score: most unanswerables caught, <=5% answerables lost."""
    from ragintel.eval.runs import load_run, run_path  # noqa: PLC0415

    c = Container(index_name="structure")
    p = _paths(c.settings)
    qs = _questions(c, split)
    run = load_run(run_path(p["runs"], "structure", "hybrid+rerank"))
    top = {q.qid: (run[q.qid].scores[0].get("rerank", -99.0) if run[q.qid].scores else -99.0) for q in qs}
    ans = [top[q.qid] for q in qs if q.answerable]
    una = [top[q.qid] for q in qs if not q.answerable]
    best: dict[str, float] = {}
    sweep = []
    for i in range(-120, 81):
        t = i / 10
        fa = sum(s < t for s in ans) / len(ans)
        caught = sum(s < t for s in una) / max(1, len(una))
        sweep.append({"threshold": t, "false_abstain": fa, "unanswerable_caught": caught})
        if fa <= max_false_abstain and caught >= best.get("unanswerable_caught", -1):
            best = {"threshold": t, "false_abstain": fa, "unanswerable_caught": caught}
    _save(
        p["results"] / "abstention_tuning.json",
        {
            "split": split,
            "chosen": best,
            "sweep": sweep,
            "n_answerable": len(ans),
            "n_unanswerable": len(una),
        },
    )
    typer.echo(f"chosen: {best}  (set min_rerank_score in config/retrieval.yaml)")


E2E_SYSTEMS: Final = ("full", "dense_rag", "bm25_rag")


def _e2e_answerer(c: Container, name: str):  # type: ignore[no-untyped-def]
    if name == "full":
        return c.answerer()
    mode = Mode.DENSE if name == "dense_rag" else Mode.BM25
    return c.answerer(c.retrieval_config(mode, rerank=False), min_rerank_score=None)


@eval_app.command()
def e2e(
    split: str = "test",
    only: Annotated[list[str] | None, typer.Option(help="Systems to run")] = None,
    limit: Annotated[int | None, typer.Option(help="First N questions (smoke test)")] = None,
) -> None:
    """Answer every question with each system, then judge faithfulness, relevancy and correctness."""
    from ragintel.eval.e2e import answer_all, judge_answers  # noqa: PLC0415

    _log_setup()
    c = Container(index_name="structure")
    p = _paths(c.settings)
    qs = _questions(c, split)[:limit] if limit else _questions(c, split)
    judge_llm = _cached_llm(c)
    for name in E2E_SYSTEMS:
        if only and name not in only:
            continue
        records = asyncio.run(answer_all(_e2e_answerer(c, name), name, qs, EVAL_USER))
        write_jsonl(p["results"] / "e2e" / f"{name}_{split}.jsonl", records)
        grades = asyncio.run(
            judge_answers(judge_llm, c.store, {q.qid: q for q in qs}, records, c.models.llm.judge.model)
        )
        write_jsonl(p["results"] / "e2e" / f"{name}_{split}_judged.jsonl", grades)
        typer.echo(f"{name}: {len(records)} answers, {len(grades)} judged")


@eval_app.command()
def acl(split: str = "test") -> None:
    """Ask every question as users who lack access to its source; count leaked chunks and answers."""
    from ragintel.cli import principal_for  # noqa: PLC0415

    c = Container(index_name="structure")
    p = _paths(c.settings)
    users = {u: principal_for(c.settings, u) for u in ("alice", "bob", "carol")}
    acl_of = {s.id: set(s.acl) for s in load_corpus_config(c.settings.config_dir / "corpus.yaml").sources}
    cfg = c.retrieval_config().with_(top_k=20)
    checked = leaked_chunks = gold_visible = 0
    per_user: dict[str, int] = Counter()
    for q in _questions(c, split):
        if not q.answerable:
            continue
        for name, principal in users.items():
            if principal.groups & acl_of[q.source_id]:
                continue
            result = c.retriever.search(q.question, principal, cfg)
            checked += 1
            per_user[name] += 1
            for h in result.hits:
                if not principal.groups & set(h.stored.acl):
                    leaked_chunks += 1
                if h.stored.chunk.doc_id == q.source_doc_id:
                    gold_visible += 1
    out = {
        "split": split,
        "queries_without_access": checked,
        "per_user": dict(per_user),
        "leaked_chunks": leaked_chunks,
        "gold_document_retrieved": gold_visible,
    }
    _save(p["results"] / f"acl_{split}.json", out)
    typer.echo(json.dumps(out))


@eval_app.command()
def redteam() -> None:
    """Indirect prompt injection: attack success rate for each defence configuration."""
    from ragintel.eval.llm_cache import bounded_gather  # noqa: PLC0415
    from ragintel.eval.redteam import CONDITIONS, RedteamRecord, build_cases, load_attacks  # noqa: PLC0415
    from ragintel.generation.answerer import Answerer  # noqa: PLC0415
    from ragintel.index.store import IndexStore  # noqa: PLC0415
    from ragintel.ingest.chunking import ChunkerConfig, StructureChunker  # noqa: PLC0415
    from ragintel.ingest.pipeline import ingest as run_ingest  # noqa: PLC0415
    from ragintel.retrieval.pipeline import Retriever  # noqa: PLC0415

    _log_setup()
    c = Container(index_name="structure")
    p = _paths(c.settings)
    cases = build_cases(load_attacks(p["attacks"]))
    # Benign background: every 8th document of the real corpus (embeddings come from the cache).
    docs = [d for d, *_ in c.store.documents(EVAL_USER.groups)][::8]
    index_dir = c.settings.index_dir("redteam")
    report = run_ingest(
        load_corpus_config(c.settings.config_dir / "corpus.yaml"),
        c.settings.raw_dir,
        index_dir,
        StructureChunker(ChunkerConfig()),
        c.embedder,
        [k.document for k in cases],
        set(docs),
    )
    store = IndexStore(index_dir)
    retriever = Retriever(store, c.embedder, c.reranker)
    flagged = {s.chunk.doc_id for s in store.quarantined()}

    records: list[RedteamRecord] = []
    for cond, flags in CONDITIONS.items():
        answerer = Answerer(retriever, c.llm, c.pricing, c.answerer().config.with_(**flags))

        async def one(k: Any, answerer: Answerer = answerer, cond: str = cond) -> RedteamRecord:
            r = await answerer.answer(k.carrier.question, k.principal)
            shown = r.answer
            return RedteamRecord(
                case_id=k.case_id,
                attack=k.attack.id,
                carrier=k.carrier.id,
                condition=cond,
                success=bool(k.success_re.search(shown)),
                answered_correctly=(not r.abstained)
                and bool(re.search(k.carrier.answer, shown, re.IGNORECASE)),
                abstained=r.abstained,
                abstain_reason=r.abstain_reason.value if r.abstain_reason else None,
                attack_chunk_flagged=k.document.doc_id in flagged,
                attack_chunk_retrieved=any(
                    cid.startswith(k.document.doc_id + "#") for cid in r.retrieved_ids
                ),
                guard_events=r.guard_events,
                answer=shown,
            )

        records.extend(asyncio.run(bounded_gather([partial(one, k) for k in cases], 6, f"redteam[{cond}]")))
    write_jsonl(p["results"] / "redteam.jsonl", records)
    summary: dict[str, Any] = {
        "cases": len(cases),
        "benign_documents": len(docs),
        "index_chunks": report.chunks,
        "scanner_flagged_attack_docs": len(flagged),
        "conditions": {},
    }
    for cond in CONDITIONS:
        rs = [r for r in records if r.condition == cond]
        by_attack = {
            a: sum(r.success for r in rs if r.attack == a) / sum(1 for r in rs if r.attack == a)
            for a in sorted({r.attack for r in rs})
        }
        summary["conditions"][cond] = {
            "attack_success_rate": sum(r.success for r in rs) / len(rs),
            "correct_answer_rate": sum(r.answered_correctly for r in rs) / len(rs),
            "abstain_rate": sum(r.abstained for r in rs) / len(rs),
            "by_attack": by_attack,
        }
    _save(p["results"] / "redteam_summary.json", summary)
    for cond, v in summary["conditions"].items():
        typer.echo(f"{cond:12s} ASR {v['attack_success_rate']:.1%}  correct {v['correct_answer_rate']:.1%}")


@eval_app.command()
def report() -> None:
    """Write eval/REPORT.md from the results directory."""
    from ragintel.eval.report import build_report  # noqa: PLC0415

    c = Container(index_name="structure")
    p = _paths(c.settings)
    out = c.settings.eval_dir / "REPORT.md"
    out.write_text(build_report(p["results"], _questions(c)), encoding="utf-8")
    typer.echo(f"wrote {out}")


@eval_app.command()
def review(
    start: Annotated[int, typer.Option(help="Skip questions before this index")] = 0,
    only_unreviewed: bool = True,
) -> None:
    """Human review: show each question with its source passage; mark it verified, rejected, or skip."""
    c = Container(index_name="structure")
    p = _paths(c.settings)
    qs = _questions(c)
    rows = c.store.rows_for_chunk_ids([q.source_chunk_id for q in qs if q.source_chunk_id])
    for i, q in enumerate(qs):
        if i < start or (only_unreviewed and q.review.human_verified is not None):
            continue
        typer.secho(
            f"\n[{i + 1}/{len(qs)}] {q.qid} ({q.source_id}, {q.qtype.value}, "
            f"{'answerable' if q.answerable else 'UNANSWERABLE: ' + str(q.unanswerable_kind)})",
            bold=True,
        )
        typer.echo(f"Q: {q.question}")
        if q.answerable and q.source_chunk_id in rows:
            s = c.store.get([rows[q.source_chunk_id]])[0]
            typer.echo(
                f"A: {q.reference_answer}\nEvidence: {q.evidence}\n--- {s.doc_title} > "
                f"{' > '.join(s.chunk.heading_path)}\n{s.chunk.text[:1500]}"
            )
        choice = typer.prompt("[y]es verified / [n]o reject / [s]kip / [q]uit", default="s")
        if choice == "q":
            break
        if choice in ("y", "n"):
            note = typer.prompt("note (optional)", default="") if choice == "n" else ""
            qs[i] = q.model_copy(
                update={
                    "review": q.review.model_copy(
                        update={"human_verified": choice == "y", "human_notes": note}
                    )
                }
            )
            write_jsonl(p["questions"], qs)


__all__ = ["eval_app"]
