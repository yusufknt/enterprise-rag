# ADR-0002: SQLite FTS5 + an exact in-memory vector index, not a vector database

**Status:** accepted

## Context
~55k chunks x 384 dimensions is 84 MB of float32. The system needs BM25, dense search, ACL filtering inside
both, and must run anywhere (`git clone && make`), including CI without services.

## Decision
- **SQLite** holds documents, chunks, per-document ACL groups and an **FTS5** index (porter stemming,
  column weights title 2.0 / headings 1.5 / body 1.0). BM25 comes from FTS5's `bm25()`.
- **Vectors** are a row-aligned `float32` matrix (`vectors.npy`, L2-normalized). Search is one exact
  matrix-vector product over all rows with the ACL mask applied before top-k: ~5 ms at this scale, recall
  1.0 by construction (no ANN approximation to explain away).
- Both live in one index directory, built once by `ragintel ingest` and opened read-only.
- Ports (`Embedder`, `Reranker`, `IndexStore`) keep the swap to pgvector/Qdrant/OpenSearch local to one
  module when the corpus outgrows a single process (roughly >5M chunks, or concurrent writers).

## Consequences
- No incremental updates: re-ingestion rebuilds the index; an embedding cache keyed by
  sha256(model, text) makes a rebuild re-embed only changed chunks.
- Exact search memory grows linearly; that is the documented trigger for moving to an ANN index.
