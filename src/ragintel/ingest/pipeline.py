"""Ingestion: manifest -> parse -> chunk -> scan -> dedupe -> embed -> index directory.

- Parsing runs in a process pool (CPU-bound); a document that fails to parse is logged and skipped,
  never silently dropped: failures are written to the index metadata.
- Boilerplate removal: a chunk whose normalized text occurs in at least ``BOILERPLATE_MIN_DOCS``
  documents (licence notices, template instructions) is dropped. It would otherwise crowd results.
- Every chunk is scanned for prompt injection; flagged chunks are stored but quarantined.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Final

import numpy as np

from ragintel.corpus.sources import CorpusConfig, DocFormat, Manifest, ManifestEntry, Source
from ragintel.domain import Chunk, ParsedDocument, StoredChunk
from ragintel.index.embedder import Embedder
from ragintel.index.store import VECTORS_NAME, IndexWriter
from ragintel.ingest.chunking import Chunker
from ragintel.ingest.injection import scan
from ragintel.ingest.parsers import parse_file

log = logging.getLogger(__name__)

BOILERPLATE_MIN_DOCS: Final = 5
MIN_CHUNK_TOKENS: Final = 8
PARSE_WORKERS: Final = 6
EMBED_LOG_EVERY: Final = 5000
_NORM: Final = re.compile(r"[^a-z]+")


def doc_id_for(entry: ManifestEntry) -> str:
    rel = PurePosixPath(entry.path).relative_to(entry.source_id)
    return f"{entry.source_id}:{rel.with_suffix('')}"


def _public_url(source: Source, entry: ManifestEntry) -> str:
    if source.public_base:
        return source.public_base + str(PurePosixPath(entry.path).relative_to(entry.source_id))
    return entry.url


def _title(source: Source, entry: ManifestEntry, parsed_title: str) -> str:
    stem = PurePosixPath(entry.path).stem
    base = parsed_title or stem.replace("-", " ")
    if not source.title_prefix:
        return base
    prefix = source.title_prefix.format(stem=stem)
    return f"{prefix}: {base}" if base and base != stem else prefix


def parse_entry(raw_dir: Path, source: Source, entry: ManifestEntry) -> ParsedDocument:
    title, blocks = parse_file(raw_dir / entry.path, source.format)
    return ParsedDocument(
        doc_id=doc_id_for(entry),
        source_id=source.id,
        title=_title(source, entry, title),
        format=source.format,
        url=_public_url(source, entry),
        sha256=entry.sha256,
        acl=source.acl,
        blocks=tuple(blocks),
    )


def _parse_job(args: tuple[str, Source, ManifestEntry]) -> ParsedDocument | tuple[str, str]:
    raw_dir, source, entry = args
    try:
        return parse_entry(Path(raw_dir), source, entry)
    except Exception as exc:
        return entry.path, f"{type(exc).__name__}: {exc}"


def _fingerprint(text: str) -> str:
    return hashlib.sha1(_NORM.sub(" ", text.lower()).strip().encode(), usedforsecurity=False).hexdigest()


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    by_source: dict[str, dict[str, int]] = field(default_factory=dict)
    by_format: dict[str, int] = field(default_factory=dict)
    boilerplate_dropped: int = 0
    quarantined: int = 0
    parse_failures: dict[str, str] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)


def ingest(  # noqa: PLR0915 - one linear pipeline; reads top to bottom
    config: CorpusConfig,
    raw_dir: Path,
    out_dir: Path,
    chunker: Chunker,
    embedder: Embedder,
    extra_documents: list[ParsedDocument] | None = None,
    only_doc_ids: set[str] | None = None,
) -> IngestReport:
    report = IngestReport()
    manifest = Manifest.load(raw_dir / "manifest.json")
    sources = {s.id: s for s in config.sources}
    jobs = [
        (str(raw_dir), sources[e.source_id], e)
        for e in manifest.entries
        if e.source_id in sources and (only_doc_ids is None or doc_id_for(e) in only_doc_ids)
    ]

    t0 = time.perf_counter()
    docs: list[ParsedDocument] = []
    with ProcessPoolExecutor(max_workers=PARSE_WORKERS) as pool:
        for result in pool.map(_parse_job, jobs, chunksize=4):
            if isinstance(result, ParsedDocument):
                docs.append(result)
            else:
                report.parse_failures[result[0]] = result[1]
                log.warning("parse failed: %s: %s", *result)
    docs.extend(extra_documents or [])
    docs.sort(key=lambda d: d.doc_id)
    report.seconds["parse"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    chunked: list[tuple[ParsedDocument, list[Chunk]]] = []
    docs_per_print: dict[str, set[str]] = defaultdict(set)
    for doc in docs:
        chunks = [c for c in chunker.chunk(doc) if c.n_tokens >= MIN_CHUNK_TOKENS]
        chunked.append((doc, chunks))
        for c in chunks:
            docs_per_print[_fingerprint(c.text)].add(doc.doc_id)
    boilerplate = {fp for fp, ids in docs_per_print.items() if len(ids) >= BOILERPLATE_MIN_DOCS}

    writer = IndexWriter(out_dir)
    texts: list[str] = []
    for doc, chunks in chunked:
        kept: list[Chunk] = []
        for c in chunks:
            if _fingerprint(c.text) in boilerplate:
                report.boilerplate_dropped += 1
                continue
            flags = scan(c.text)
            kept.append(c.model_copy(update={"injection_flags": flags}) if flags else c)
        if not kept:
            continue
        rows = writer.add(doc, kept)
        for row, c in zip(rows, kept, strict=True):
            stored = StoredChunk(
                row=row, chunk=c, doc_title=doc.title, source_id=doc.source_id, url=doc.url, acl=doc.acl
            )
            texts.append(stored.indexed_text)
            report.quarantined += bool(c.injection_flags)
        stats = report.by_source.setdefault(doc.source_id, {"documents": 0, "chunks": 0})
        stats["documents"] += 1
        stats["chunks"] += len(kept)
        report.by_format[doc.format.value] = report.by_format.get(doc.format.value, 0) + 1
        report.documents += 1
        report.chunks += len(kept)
    report.seconds["chunk"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    parts = []
    for i in range(0, len(texts), EMBED_LOG_EVERY):
        parts.append(embedder.embed_documents(texts[i : i + EMBED_LOG_EVERY]))
        log.info("embedded %d/%d chunks", min(i + EMBED_LOG_EVERY, len(texts)), len(texts))
    vectors = np.concatenate(parts) if parts else np.zeros((0, embedder.dim), dtype=np.float32)
    np.save(out_dir / VECTORS_NAME, vectors.astype(np.float32))
    report.seconds["embed"] = time.perf_counter() - t0

    writer.set_meta(
        {
            "embedding_model": embedder.model_id,
            "embedding_dim": str(embedder.dim),
            "chunker": chunker.name,
            "manifest_sha256": hashlib.sha256((raw_dir / "manifest.json").read_bytes()).hexdigest(),
            "report": json.dumps(report.__dict__, default=str),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    writer.close()
    return report


__all__ = ["DocFormat", "IngestReport", "ingest", "parse_entry"]
