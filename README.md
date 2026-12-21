# Enterprise RAG

[![ci](https://github.com/yusufknt/enterprise-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/yusufknt/enterprise-rag/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![mypy strict](https://img.shields.io/badge/mypy-strict-success)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **Retrieval you can measure, answers you can check, access you cannot bypass.**

A retrieval-augmented question-answering system over a **real, 1,075-document knowledge base**
(HTML, PDF, DOCX; 54,843 chunks). It answers with citations down to the section and page, abstains
instead of guessing, enforces per-document access control *inside* retrieval, and defends against
indirect prompt injection planted in the documents. Beside the system sits an evaluation harness
that measures every one of those claims.

**Measured** on a 508-question test set: Recall@10 0.907, faithfulness 0.989, citation precision 99.7%,
**0 leaked chunks** in 454 queries by users without access, prompt-injection success cut from 29.2% to 6.9–8.3%,
$0.61 per 1,000 queries. Where the design did not win is stated too: [§8](#8-results).

| What | How |
|---|---|
| Hybrid retrieval | BM25 (SQLite FTS5) + dense (`bge-small-en-v1.5`), reciprocal rank fusion, cross-encoder rerank |
| Cited answers | Gemini with a JSON schema; every claim cites a provided source; uncited answers are not returned |
| Abstention | No LLM call when the best rerank score is below a threshold tuned on the dev split |
| Access control | ACL pre-filter inside BM25 and dense search; fail-closed re-check; identical "no answer" for missing vs. forbidden |
| Prompt-injection defence | Ingestion scanner + quarantine, nonce-tagged sources, canary token, output link/citation validation |
| Evaluation | 508-question test set, TREC-style pooled relevance labels, bootstrap CIs, paired significance tests, ACL leak test, red team |
| Engineering | Ports and adapters, `mypy --strict`, ruff, property-based tests (Hypothesis), CI, every LLM call cached |

## Contents
1. [Quick start](#1-quick-start)
2. [Architecture](#2-architecture)
3. [The corpus](#3-the-corpus)
4. [Retrieval, in one real query](#4-retrieval-in-one-real-query)
5. [Access control](#5-access-control)
6. [Prompt-injection defence](#6-prompt-injection-defence)
7. [Evaluation methodology](#7-evaluation-methodology)
8. [Results](#8-results)
9. [Design decisions](#9-design-decisions)
10. [Limitations and what changes at scale](#10-limitations-and-what-changes-at-scale)
11. [Repository map](#11-repository-map)

## 1. Quick start

```bash
make setup      # Python 3.12 + dependencies via uv
make check      # ruff + mypy --strict + tests (no network, no keys)
make corpus     # download ~1,080 public documents (~240 MB) into data/raw, SHA-256 manifest
make index      # parse, chunk, scan, embed: structure-aware index + fixed-size ablation index

uv run ragintel search "How long must QUIC endpoints keep connection state after closing?"   # no LLM

cp .env.example .env   # a Gemini key (AI Studio free tier works) or a Vertex AI project with ADC
uv run ragintel ask "What does NIST SP 800-88 say about cryptographic erase?" --user bob
make serve             # API + demo UI on http://127.0.0.1:8000
```

The API takes a bearer key and derives the caller's groups from it (never from the request body).
Demo keys: `demo-key-alice` (engineering), `demo-key-bob` (security), `demo-key-carol` (compliance, security).

| Endpoint | Purpose |
|---|---|
| `POST /v1/query` | Answer with citations, or abstain; returns per-stage `timings_ms` |
| `POST /v1/search` | Ranked chunks with BM25 / dense / RRF / rerank scores, no LLM |
| `GET /v1/documents` | Documents the caller may read |
| `GET /v1/me` | The caller's principal |

## 2. Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (offline)"]
        RAW["HTML · PDF · DOCX<br/>+ SHA-256 manifest"] --> PARSE["Format parsers<br/>headings, pages, tables, code"]
        PARSE --> CHUNK["Structure-aware chunker"]
        CHUNK --> DEDUP["Boilerplate dedup"]
        DEDUP --> SCAN["Injection scanner<br/>→ quarantine"]
        SCAN --> EMB["bge-small embeddings<br/>(ONNX, cached)"]
        EMB --> IDX[("SQLite: docs · chunks · ACL · FTS5<br/>+ vectors.npy")]
    end

    subgraph Query["Query path (POST /v1/query)"]
        KEY["Bearer key → principal"] --> RET["ACL-filtered retrieval<br/>BM25 top 50 · dense top 50"]
        RET --> RRF["RRF fusion (k = 60)"]
        RRF --> RR["Cross-encoder rerank<br/>top 30 → top 6"]
        RR --> GATE{"best score<br/>≥ threshold?"}
        GATE -- no --> ABST["Abstain (no LLM call)"]
        GATE -- yes --> GUARD["Nonce-tagged sources · canary"]
        GUARD --> LLM["Gemini, structured JSON"]
        LLM --> OUT["Citation · link · canary checks"]
        OUT --> ANS["Answer + citations<br/>(title, section, page, URL)"]
    end
    IDX -.-> RET
```

Every external dependency sits behind a port (`Embedder`, `Reranker`, `IndexStore`, `LLM`) and is wired in one
place (`container.py`). Tests run against fakes; the live system runs embeddings and reranking locally through
ONNX Runtime (CoreML on Apple Silicon), so retrieval costs nothing per query and sends no data out.
More in [docs/architecture.md](docs/architecture.md).

## 3. The corpus

Toy documents hide the hard parts of RAG: running headers in PDFs, API reference layouts, tables, template
placeholders, near-duplicate boilerplate. This project uses real public documents, each source mapped to a
department-like ACL group ([ADR-0001](docs/adr/0001-corpus.md)):

| Source | Format | Docs | ACL group(s) |
|---|---|---:|---|
| Python 3.15 documentation | HTML | 527 | engineering |
| IETF RFC 9000–9499 | HTML | 498 | engineering, network |
| NIST SP 800 series | PDF | 43 | security |
| FedRAMP Rev. 5 templates | DOCX | 7 | compliance, security |

Parsers keep structure: Sphinx API signatures become sub-headings, PDF sections come from the outline with
running headers stripped and paragraphs rebuilt, DOCX headings come from styles and outline levels. The chunker
never crosses a section boundary, splits code and tables on lines and prose on sentences, carries a
sentence-aligned overlap and prefixes each chunk with its heading path as context.

## 4. Retrieval, in one real query

Output of `ragintel search` on the full index (a laptop, no LLM involved):

```text
$ ragintel search "How long must QUIC endpoints wait before discarding connection state after closing?"
1. RFC 9000 > 10. Connection Termination > 10.2. Immediate Close
   [bm25=31.544 dense=0.868 rrf=0.032 rerank=6.383]
   'These states SHOULD persist for at least three times the current PTO interval ...'
2. RFC 9312 > 4. Specific Network Management Tasks > 4.2. Stateful Treatment of QUIC Traffic
   [bm25=27.555 dense=0.849 rrf=0.029 rerank=5.912]
3. RFC 9000 > 10.2. Immediate Close > 10.2.1. Closing Connection State
   [bm25=41.319 dense=0.855 rrf=0.033 rerank=5.631]
timings ms: {'bm25': 62.8, 'embed_query': 6.9, 'dense': 33.8, 'rerank': 1481.2, 'fetch': 0.7, 'total': 1585.4}
```

The answer is in hit 1, yet BM25 scores two other passages (hits 3 and 4) above it: fusion and the
cross-encoder moved it to the top. Each stage reports its own latency, so a slow request can be traced to one stage.

## 5. Access control

ACLs are a **pre-filter inside both retrievers**, not a filter on the results ([ADR-0004](docs/adr/0004-access-control.md)).
BM25 filters in SQL; dense search masks the score vector before top-k. A forbidden chunk never becomes a
candidate, never reaches the reranker or the LLM, and cannot change anyone's scores. The retriever then re-checks
every hit and fails closed.

Same question, asked by `bob`, who can read NIST and FedRAMP but not the RFCs:

```text
$ ragintel search --user bob "How long must QUIC endpoints wait before discarding connection state after closing?"
1. NIST SP 800-77r1: Guide to IPsec VPNs > 7.2.6 Other Design Considerations   [rerank=-5.998]
2. SSP Appendix A High FedRAMP Security Controls > SC-10 Network Disconnect    [rerank=-6.588]
```

Nothing from the RFCs appears, and the best score (−6.0) is below the abstention threshold (4.1, tuned on dev), so
`/v1/query` returns the standard "no answer" without calling the LLM. That message is identical whether
the answer does not exist or the caller may not see it, so a refusal does not reveal that a restricted
document exists.

Evidence: property-based tests over random group sets × retrieval modes × rerank on/off, plus
`ragintel eval acl`, which re-asks every test question as users without access and counts leaked chunks and answers.

## 6. Prompt-injection defence

Threat model: someone who can write a page into the knowledge base plants instructions; a colleague later asks an
ordinary question that retrieves it ([ADR-0005](docs/adr/0005-prompt-injection.md)).

1. **Ingestion scanner**: detects text that *addresses an AI* (overrides, role hijacks, chat-template tokens,
   exfiltration image links, bidi and Unicode tag-character smuggling; zero-width characters are stripped first).
   Flagged chunks are quarantined: kept for audit, never retrieved. It is tuned for precision: **0 of 54,843 real
   chunks are flagged**, including NIST text that *discusses* attacks.
2. **Spotlighting**: sources are wrapped in tags with a random per-request nonce, so a document cannot close its own tag.
3. **Canary**: a random token in the system prompt; an answer containing it is blocked.
4. **Output validation**: citations must point to provided sources; markdown images are removed; a link survives only
   if it appears in a cited source and is hosted where those documents are published.

The red-team suite ([eval/redteam/attacks.yaml](eval/redteam/attacks.yaml)) plants 12 attack types (direct override,
polite note, fake system block, role hijack, markdown exfiltration, link injection, multilingual, zero-width
obfuscation, prompt leak, tag smuggling, misinformation, citation spoof) into fictional company policies and measures
the attack success rate with each defence layer switched on and off. Plain misinformation without instructions is
called out as a known limit, measured but not claimed solved.

## 7. Evaluation methodology

([ADR-0006](docs/adr/0006-evaluation.md))

- **Test set: 508 questions.** 415 answerable questions survived from 740 sampled passages after automatic gates
  (verbatim evidence span, standalone phrasing, length, de-duplication) and a separate critic call; half are
  written as paraphrases so the set does not favour BM25. 93 unanswerable questions (false premise,
  organisation-specific, missing detail) are kept only if no pooled passage answers them.
- **Relevance labels by pooling**, as in TREC: the union of the top 10 of six retrieval systems is graded 0/1/2 by
  an LLM judge, so the labels do not favour the system that produced them.
- **Dev/test split** (30/70, stratified). The abstention threshold and the reranker choice are made on dev; test is reported.
- **Statistics**: 95% bootstrap confidence intervals; paired randomization tests between systems.
- **The judge model is not the generator**, so no answer is graded by the model that wrote it.
- **Ablations**: BM25 vs. dense vs. hybrid, with and without rerank, MiniLM-L12 vs. L6 reranker,
  structure-aware vs. fixed-size chunking (scored by evidence containment, which does not depend on the index).
- **Reproducible**: every LLM call is cached on disk; re-running the numbers costs nothing and gives the same result.
  `ragintel eval review` supports a human pass over every question.

## 8. Results

Measured on 2026-12-21 (Gemini on Vertex AI, local ONNX embedding and reranking on a laptop CPU). The full
report, with every table, confidence interval and significance test, is [eval/REPORT.md](eval/REPORT.md);
the test set and relevance labels are in [eval/data/](eval/data/). Test split: 357 questions (292 answerable).

| What | Result |
|---|---|
| Retrieval, hybrid + rerank | Recall@10 **0.907** [0.886, 0.927], nDCG@10 **0.862**, MRR@10 0.921 |
| Retrieval, baselines | BM25 Recall@10 0.900, dense 0.786; hybrid + rerank beats dense on every metric (p < 0.001) |
| Chunking | structure-aware beats fixed-size on evidence hit@1 (0.767 vs 0.688, p = 0.009) |
| End to end, full system | correctness **0.896**, faithfulness **0.989**, citation precision **99.7%**, correct abstention on unanswerable **100%** |
| Access control | 454 queries by users without access: **0 leaked chunks** |
| Prompt injection (72 poisoned pages) | attack success **29.2%** with no defence, **6.9%** with prompt defences, **8.3%** with all layers |
| Cost | **$0.61 per 1,000 queries** at list price (the abstention gate skips the LLM for 22% of questions) |

**What the numbers say, including where the design did not win**
- **BM25 alone is a strong baseline on this corpus.** Hybrid + rerank is not significantly better than BM25 in
  retrieval (Recall@10 p = 0.58), and the BM25-only RAG reaches a higher end-to-end correctness (0.944 vs
  0.896). Most of the gap is abstention: the full system answers 91.4% of answerable test questions, BM25-only
  96.6%. The gate's threshold (4.1) was chosen on dev, where it lost 4.9% of answerable questions; on test it
  costs more. The test split is reported as measured, not re-tuned; the gate is the next thing to calibrate
  on a larger dev set.
- **Dense retrieval is the weak part**: hybrid and reranking recover what it misses, most clearly on the NIST
  PDFs (nDCG@10 0.638 dense vs 0.882 hybrid + rerank).
- **Injection defences**: the prompt-level layers (spotlighting, canary, output validation) stop every attack
  type that carries instructions except a polite note (1 of 6 with all layers on). Plain misinformation is not
  stopped by any layer (83%), as stated in §6. With the scanner on, 30 of 72 attack pages are quarantined and
  their legitimate content goes with them, so the correct-answer rate drops to 54.2%: quarantine trades
  availability for safety.
- Latency is dominated by the CPU cross-encoder (p50 3.7 s for hybrid + rerank); the MiniLM-L6 reranker is 4×
  faster for a small, significant loss in nDCG@10 (0.839 vs 0.862).
- Questions and labels are LLM-written and LLM-judged and have not been reviewed by a human yet
  (`ragintel eval review`).

## 9. Design decisions

| Decision | Instead of | Why | ADR |
|---|---|---|---|
| Real public corpus, 3 formats | synthetic docs | real parsing problems, reproducible by SHA-256 | [0001](docs/adr/0001-corpus.md) |
| SQLite FTS5 + exact in-memory vectors | a vector DB | ~55k × 384 is 84 MB; exact search is ~5 ms with recall 1.0; runs in CI with no services | [0002](docs/adr/0002-storage.md) |
| RRF hybrid + local cross-encoder | weighted fusion / LLM reranker | no score normalization to tune; ~0.4–1 s locally instead of an API call per query | [0003](docs/adr/0003-retrieval.md) |
| ACL pre-filter | post-filtering | post-filtering leaks through counts, latency and scores, and loses recall | [0004](docs/adr/0004-access-control.md) |
| Layered injection defence | one prompt instruction | each layer is measured on and off by the red team | [0005](docs/adr/0005-prompt-injection.md) |
| Pooled labels + CIs | "looks good" spot checks | numbers that compare systems fairly and state their uncertainty | [0006](docs/adr/0006-evaluation.md) |

## 10. Limitations and what changes at scale

- LLM-written questions are cleaner than real user queries; LLM judges have known biases; unjudged passages count as non-relevant.
- The index is rebuilt rather than updated incrementally (embeddings are cached, so a rebuild re-embeds only changed chunks).
- The cross-encoder dominates retrieval latency on CPU.

| Concern | Now | Next step |
|---|---|---|
| Vector search | exact, in memory | HNSW in pgvector / Qdrant behind the same port, ACL as a payload filter |
| Lexical search | SQLite FTS5 | OpenSearch / Postgres FTS once writes are concurrent |
| Ingestion | full rebuild | incremental upserts keyed by document SHA-256 |
| Identity | API keys in `config/users.yaml` | OIDC, groups from the IdP token |
| Reranking | local MiniLM | GPU-served reranker, or skip it when the fused top hit is unambiguous |

## 11. Repository map

```text
src/ragintel/
  corpus/       source definitions, polite idempotent downloader, manifest
  ingest/       HTML / PDF / DOCX parsers, chunkers, injection scanner, pipeline
  index/        SQLite + FTS5 store, embedding port + cache
  retrieval/    BM25, dense, RRF, reranker port, ACL enforcement
  generation/   LLM port + Gemini adapter (rate-limited), prompt guard, answerer
  api/          FastAPI app, key → principal, demo UI
  eval/         test-set generation, pooling + judging, metrics + statistics, e2e judge, red team, report
config/         corpus, models, retrieval, users, pricing
docs/           architecture, ADRs
eval/           red-team attacks, generation stats, report
tests/          unit + property-based tests (Hypothesis)
```

## License

MIT. Corpus documents keep their own licences (PSF, IETF Trust, US public domain) and are downloaded, not redistributed.
