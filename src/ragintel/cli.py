"""Command line: corpus, ingestion, search/ask, API server and evaluation."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Annotated

import typer

from ragintel.config import Settings, load_users
from ragintel.container import Container
from ragintel.corpus.fetch import fetch_corpus
from ragintel.corpus.sources import load_corpus_config
from ragintel.domain import Principal
from ragintel.ingest.chunking import CHUNKERS, ChunkerConfig
from ragintel.retrieval.pipeline import Mode

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Enterprise RAG Intelligence")
corpus_app = typer.Typer(no_args_is_help=True, help="Download the document corpus.")
app.add_typer(corpus_app, name="corpus")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def principal_for(settings: Settings, user: str) -> Principal:
    for u in load_users(settings).users:
        if u.user_id == user:
            return Principal(user_id=u.user_id, groups=frozenset(u.groups))
    raise typer.BadParameter(f"unknown user {user!r}; see config/users.yaml")


@corpus_app.command("fetch")
def corpus_fetch(only: Annotated[list[str] | None, typer.Option(help="Source ids to fetch")] = None) -> None:
    """Download every source in config/corpus.yaml into data/raw (idempotent)."""
    _setup_logging(True)
    s = Settings()
    manifest = fetch_corpus(load_corpus_config(s.config_dir / "corpus.yaml"), s.raw_dir, set(only or []))
    typer.echo(f"{len(manifest.entries)} files; {len(manifest.failures)} failures")
    for url, err in manifest.failures.items():
        typer.echo(f"  failed: {url}: {err}")


@app.command()
def ingest(
    chunker: Annotated[str, typer.Option(help="structure | fixed")] = "structure",
    name: Annotated[str | None, typer.Option(help="Index name (default: the chunker name)")] = None,
) -> None:
    """Parse, chunk, scan, embed and index the downloaded corpus into data/index/<name>."""
    from ragintel.ingest.pipeline import ingest as run_ingest  # noqa: PLC0415 - avoids loading parsers for other commands

    _setup_logging(True)
    s = Settings()
    c = Container(s)
    if chunker not in CHUNKERS:
        raise typer.BadParameter(f"chunker must be one of {sorted(CHUNKERS)}")
    report = run_ingest(
        load_corpus_config(s.config_dir / "corpus.yaml"),
        s.raw_dir,
        s.index_dir(name or chunker),
        CHUNKERS[chunker](ChunkerConfig()),
        c.embedder,
    )
    typer.echo(json.dumps(report.__dict__, indent=1, default=str))


@app.command()
def search(
    query: str,
    user: Annotated[str, typer.Option(help="User id from config/users.yaml")] = "dana",
    mode: Annotated[Mode, typer.Option()] = Mode.HYBRID,
    rerank: Annotated[bool, typer.Option()] = True,
    k: Annotated[int, typer.Option()] = 5,
    index: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Show the top retrieved chunks (no LLM call)."""
    c = Container(index_name=index)
    result = c.retriever.search(
        query, principal_for(c.settings, user), c.retrieval_config(mode, rerank).with_(top_k=k)
    )
    for i, h in enumerate(result.hits, 1):
        ch = h.stored.chunk
        scores = " ".join(f"{k}={v:.3f}" for k, v in h.scores.items())
        typer.echo(f"{i}. {h.stored.doc_title} > {' > '.join(ch.heading_path)}  [{scores}]")
        typer.echo(f"   {ch.text[:220]!r}")
    typer.echo(f"timings ms: { {k: round(v, 1) for k, v in result.timings_ms.items()} }")


@app.command()
def ask(
    question: str,
    user: Annotated[str, typer.Option(help="User id from config/users.yaml")] = "dana",
    index: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Answer a question with citations (or abstain)."""
    c = Container(index_name=index)
    result = asyncio.run(c.answerer().answer(question, principal_for(c.settings, user)))
    typer.echo(result.answer)
    for cit in result.citations:
        pages = f" p.{cit.page_start}" if cit.page_start else ""
        typer.echo(f"  [{cit.n}] {cit.title} > {cit.section}{pages}  {cit.url}")
    if result.abstained:
        typer.echo(f"  (abstained: {result.abstain_reason})")
    typer.echo(f"  {result.timings_ms.get('total', 0):.0f} ms, ${result.cost_usd:.6f}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the HTTP API (FastAPI) and the demo UI."""
    import uvicorn  # noqa: PLC0415

    uvicorn.run("ragintel.api.app:create_app", factory=True, host=host, port=port)


def _register_eval() -> None:
    from ragintel.eval.cli import eval_app  # noqa: PLC0415

    app.add_typer(eval_app, name="eval")


_register_eval()

if __name__ == "__main__":
    app()


__all__ = ["Path", "app"]
