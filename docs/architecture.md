# Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline, `ragintel ingest`)"]
        RAW["data/raw<br/>HTML · PDF · DOCX<br/>+ SHA-256 manifest"] --> PARSE["Format parsers<br/>headings, pages, tables, code"]
        PARSE --> CHUNK["Structure-aware chunker<br/>section-bounded, sentence overlap"]
        CHUNK --> DEDUP["Boilerplate dedup<br/>(text in >= 5 docs)"]
        DEDUP --> SCAN["Injection scanner<br/>flag -> quarantine"]
        SCAN --> EMB["bge-small embeddings<br/>(ONNX, cached)"]
        EMB --> IDX[("index.sqlite<br/>docs · chunks · ACL · FTS5<br/>+ vectors.npy")]
    end

    subgraph Query["Query path (`POST /v1/query`)"]
        KEY["Bearer key -> principal<br/>(groups from config, never request)"] --> RET
        RET["Retrieve with ACL pre-filter<br/>BM25 top 50 · dense top 50"] --> RRF["RRF fusion (k = 60)"]
        RRF --> RR["Cross-encoder rerank<br/>top 30 -> top 6"]
        RR --> GATE{"best score<br/>>= threshold?"}
        GATE -- no --> ABST["Abstain<br/>(no LLM call)"]
        GATE -- yes --> GUARD["Quarantine check ·<br/>nonce-tagged sources · canary"]
        GUARD --> LLM["Gemini (structured JSON)<br/>answerable + cited answer"]
        LLM --> OUT["Output checks<br/>citations · links · canary"]
        OUT --> ANS["Answer + citations<br/>(title, section, page, URL)"]
    end
    IDX -.-> RET
```

## Modules

| Path | Responsibility |
|---|---|
| `corpus/` | Source definitions (`config/corpus.yaml`), polite idempotent downloader, manifest |
| `ingest/parsers/` | HTML (Sphinx API signatures as sub-headings, tables, code), PDF (outline-driven sections, running header removal, paragraph rebuild), DOCX (styles, outline levels, tables in order) |
| `ingest/chunking.py` | Structure-aware chunker and fixed-size baseline |
| `ingest/injection.py` | Ingestion-time prompt-injection scanner |
| `ingest/pipeline.py` | Parse (process pool) -> chunk -> dedup -> scan -> embed -> write |
| `index/` | SQLite + FTS5 store, embedding port + cache |
| `retrieval/` | BM25 query builder, dense search, RRF, reranker port, ACL enforcement |
| `generation/` | LLM port + Gemini adapter, prompt guard, answerer (abstention, citations) |
| `api/` | FastAPI app, key -> principal, demo UI |
| `eval/` | Test-set generation, pooling + judging, runs, metrics + statistics, end-to-end judge, red team, report |

## Request lifecycle and its latency budget

Measured numbers are in `eval/REPORT.md`; on an M-series laptop the cross-encoder dominates retrieval, and the
LLM call dominates the end-to-end time. Every stage's timing is returned in the API response
(`timings_ms`) so a slow request can be attributed to a stage.

## What changes at scale

| Concern | Now | Next step |
|---|---|---|
| Vector search | exact, in-memory, ~55k x 384 | ANN (HNSW) in pgvector / Qdrant behind the same port, ACL as a payload filter |
| Lexical search | SQLite FTS5 | OpenSearch / Postgres FTS when writes are concurrent |
| Ingestion | full rebuild, cached embeddings | incremental upserts keyed by document SHA-256 |
| Identity | API keys in `config/users.yaml` | OIDC; groups from the IdP token |
| Reranking | local MiniLM cross-encoder | GPU-served reranker, or skip rerank when the fused top hit is unambiguous |
