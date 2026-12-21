"""SQLite store: documents, chunks, per-document ACL groups, and an FTS5 BM25 index.

The vector matrix lives next to the database (``vectors.npy``), row-aligned with ``chunks.row``.
An index directory is written once by the ingestion pipeline and then opened read-only.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from ragintel.domain import Chunk, ParsedDocument, StoredChunk

DB_NAME: Final = "index.sqlite"
VECTORS_NAME: Final = "vectors.npy"
# FTS5 column weights: title, heading path, body.
BM25_WEIGHTS: Final = (2.0, 1.5, 1.0)

SCHEMA: Final = """
CREATE TABLE documents (
    doc_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, title TEXT NOT NULL, format TEXT NOT NULL,
    url TEXT NOT NULL, sha256 TEXT NOT NULL, n_chunks INTEGER NOT NULL
);
CREATE TABLE doc_groups (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id), grp TEXT NOT NULL, PRIMARY KEY (doc_id, grp)
);
CREATE INDEX doc_groups_grp ON doc_groups(grp);
CREATE TABLE chunks (
    row INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, doc_id TEXT NOT NULL REFERENCES documents(doc_id),
    ordinal INTEGER NOT NULL, text TEXT NOT NULL, heading_path TEXT NOT NULL, page_start INTEGER,
    page_end INTEGER, n_tokens INTEGER NOT NULL, injection_flags TEXT NOT NULL, quarantined INTEGER NOT NULL
);
CREATE INDEX chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE chunks_fts USING fts5(title, headings, body, tokenize = 'porter unicode61');
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class IndexWriter:
    """Builds a fresh index database. Rows are assigned densely from 0 in insertion order."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        db_path = directory / DB_NAME
        if db_path.exists():
            db_path.unlink()
        self._db = sqlite3.connect(db_path)
        self._db.executescript(SCHEMA)
        self._next_row = 0

    def add(self, doc: ParsedDocument, chunks: Sequence[Chunk]) -> list[int]:
        db = self._db
        db.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
            (doc.doc_id, doc.source_id, doc.title, doc.format.value, doc.url, doc.sha256, len(chunks)),
        )
        db.executemany(
            "INSERT INTO doc_groups VALUES (?, ?)", [(doc.doc_id, g) for g in sorted(set(doc.acl))]
        )
        rows: list[int] = []
        for c in chunks:
            row = self._next_row
            self._next_row += 1
            rows.append(row)
            db.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row,
                    c.chunk_id,
                    c.doc_id,
                    c.ordinal,
                    c.text,
                    json.dumps(c.heading_path),
                    c.page_start,
                    c.page_end,
                    c.n_tokens,
                    json.dumps(c.injection_flags),
                    int(bool(c.injection_flags)),
                ),
            )
            db.execute(
                "INSERT INTO chunks_fts(rowid, title, headings, body) VALUES (?, ?, ?, ?)",
                (row, doc.title, " ".join(c.heading_path), c.text),
            )
        return rows

    def set_meta(self, values: dict[str, str]) -> None:
        self._db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", list(values.items()))

    def close(self) -> None:
        self._db.commit()
        self._db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
        self._db.commit()
        self._db.close()


class IndexStore:
    """Read-only access to a built index.

    Retrieval runs in worker threads (API thread pool, eval answerers). One sqlite3 connection shared by
    threads interleaves cursors and returns rows from another query, so each thread gets its own
    read-only connection.
    """

    def __init__(self, directory: Path) -> None:
        db_path = directory / DB_NAME
        if not db_path.exists():
            raise FileNotFoundError(f"no index at {directory}; run `ragintel ingest` first")
        self.directory = directory
        self._uri = f"file:{db_path}?mode=ro"
        self._local = threading.local()
        self.n_chunks: int = self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        self._mask_cache: dict[frozenset[str], npt.NDArray[np.bool_]] = {}
        self._doc_acl: dict[str, tuple[str, ...]] = {}
        for doc_id, grp in self._db.execute("SELECT doc_id, grp FROM doc_groups ORDER BY doc_id, grp"):
            self._doc_acl[doc_id] = (*self._doc_acl.get(doc_id, ()), grp)
        quarantined = self._db.execute("SELECT row FROM chunks WHERE quarantined = 1").fetchall()
        self._quarantine = np.zeros(self.n_chunks, dtype=bool)
        self._quarantine[[r for (r,) in quarantined]] = True

    @property
    def _db(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._uri, uri=True)
            self._local.conn = conn
        return conn

    def meta(self) -> dict[str, str]:
        return dict(self._db.execute("SELECT key, value FROM meta"))

    def load_vectors(self) -> npt.NDArray[np.float32]:
        vectors: npt.NDArray[np.float32] = np.load(self.directory / VECTORS_NAME, mmap_mode="r")
        if vectors.shape[0] != self.n_chunks:
            raise ValueError(f"vector rows {vectors.shape[0]} != chunk rows {self.n_chunks}")
        return vectors

    def allowed_mask(
        self, groups: frozenset[str], include_quarantined: bool = False
    ) -> npt.NDArray[np.bool_]:
        """Boolean mask over rows the given groups may read (the ACL pre-filter for vector search)."""
        key = groups | ({"\0quarantine"} if include_quarantined else set())
        if key not in self._mask_cache:
            mask = np.zeros(self.n_chunks, dtype=bool)
            if groups:
                marks = ",".join("?" * len(groups))
                sql = (
                    "SELECT c.row FROM chunks c WHERE c.doc_id IN "  # noqa: S608 - placeholders only
                    f"(SELECT doc_id FROM doc_groups WHERE grp IN ({marks}))"
                )
                rows = [r for (r,) in self._db.execute(sql, sorted(groups))]
                mask[rows] = True
            if not include_quarantined:
                mask &= ~self._quarantine
            self._mask_cache[key] = mask
        return self._mask_cache[key]

    def bm25(
        self, match: str, groups: frozenset[str], limit: int, include_quarantined: bool = False
    ) -> list[tuple[int, float]]:
        """Top rows by BM25 among chunks readable by ``groups``. Higher score is better."""
        if not groups:
            return []
        marks = ",".join("?" * len(groups))
        w = ", ".join(str(x) for x in BM25_WEIGHTS)
        quarantine = "" if include_quarantined else "AND c.quarantined = 0"
        sql = f"""
            SELECT f.rowid, bm25(chunks_fts, {w}) AS s
            FROM chunks_fts f JOIN chunks c ON c.row = f.rowid
            WHERE chunks_fts MATCH ? {quarantine}
              AND c.doc_id IN (SELECT doc_id FROM doc_groups WHERE grp IN ({marks}))
            ORDER BY s LIMIT ?
        """  # noqa: S608 - only placeholders and constants are interpolated
        return [(int(r), -float(s)) for r, s in self._db.execute(sql, (match, *sorted(groups), limit))]

    def get(self, rows: Iterable[int]) -> list[StoredChunk]:
        rows = list(rows)
        if not rows:
            return []
        marks = ",".join("?" * len(rows))
        sql = f"""
            SELECT c.row, c.chunk_id, c.doc_id, c.ordinal, c.text, c.heading_path, c.page_start, c.page_end,
                   c.n_tokens, c.injection_flags, d.title, d.source_id, d.url
            FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.row IN ({marks})
        """  # noqa: S608 - placeholders only
        by_row: dict[int, StoredChunk] = {}
        for r in self._db.execute(sql, rows):
            chunk = Chunk(
                chunk_id=r[1],
                doc_id=r[2],
                ordinal=r[3],
                text=r[4],
                heading_path=tuple(json.loads(r[5])),
                page_start=r[6],
                page_end=r[7],
                n_tokens=r[8],
                injection_flags=tuple(json.loads(r[9])),
            )
            by_row[r[0]] = StoredChunk(
                row=r[0], chunk=chunk, doc_title=r[10], source_id=r[11], url=r[12], acl=self._doc_acl[r[2]]
            )
        return [by_row[r] for r in rows if r in by_row]

    def rows_for_chunk_ids(self, chunk_ids: Sequence[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in range(0, len(chunk_ids), 500):
            batch = list(chunk_ids[i : i + 500])
            marks = ",".join("?" * len(batch))
            sql = f"SELECT chunk_id, row FROM chunks WHERE chunk_id IN ({marks})"  # noqa: S608
            out.update(dict(self._db.execute(sql, batch)))
        return out

    def iter_chunks(self) -> Iterable[tuple[int, str, str, int, str]]:
        """(row, chunk_id, doc_id, n_tokens, source_id) for every chunk, in row order."""
        sql = """SELECT c.row, c.chunk_id, c.doc_id, c.n_tokens, d.source_id
                 FROM chunks c JOIN documents d ON d.doc_id = c.doc_id ORDER BY c.row"""
        yield from self._db.execute(sql)

    def quarantined(self) -> list[StoredChunk]:
        rows = [r for (r,) in self._db.execute("SELECT row FROM chunks WHERE quarantined = 1")]
        return self.get(rows)

    def documents(self, groups: frozenset[str]) -> list[tuple[str, str, str, str]]:
        """(doc_id, title, source_id, url) of documents readable by ``groups``."""
        if not groups:
            return []
        marks = ",".join("?" * len(groups))
        sql = f"""SELECT doc_id, title, source_id, url FROM documents WHERE doc_id IN
                  (SELECT doc_id FROM doc_groups WHERE grp IN ({marks})) ORDER BY doc_id"""  # noqa: S608
        return list(self._db.execute(sql, sorted(groups)))

    def doc_acl(self, doc_id: str) -> tuple[str, ...]:
        return self._doc_acl[doc_id]
