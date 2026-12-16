# ADR-0003: Hybrid retrieval (BM25 + dense, RRF) with a local cross-encoder reranker

**Status:** accepted

## Context
Lexical search wins on identifiers (`asyncio.TaskGroup`, `AC-2(3)`, `RFC 9110`), dense search wins on
paraphrases. Enterprise questions contain both.

## Decision
1. BM25 top 50 and dense top 50 (BAAI/bge-small-en-v1.5), each pre-filtered by ACL.
2. Reciprocal rank fusion, k = 60 (no score normalization to tune).
3. A cross-encoder (ms-marco-MiniLM-L12, ONNX) rescores the fused top 30; the top 6 go to the LLM.
4. Every chunk is indexed with a contextual header: document title and heading path.
All three models run locally through ONNX Runtime (CoreML on Apple Silicon): no per-query API cost, no data
leaving the machine for retrieval, reproducible scores.

## Alternatives
- Weighted score fusion: needs per-corpus normalization and a tuned weight; RRF is robust without either.
- An LLM as reranker: better on hard cases but ~1 s and real cost per query; the cross-encoder takes ~0.4 s
  locally.
- Larger embedding models: measured trade-off left as future work; the reranker recovers most of the gap.

## Consequences
The reranker dominates retrieval latency. MiniLM-L6 is benchmarked as a faster alternative (see the report).
