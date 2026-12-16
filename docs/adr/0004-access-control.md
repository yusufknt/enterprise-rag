# ADR-0004: Access control is a pre-filter inside retrieval

**Status:** accepted

## Decision
- Each document carries ACL groups; a principal (from the API key, never from the request body) has groups.
- **BM25** filters in SQL (`doc_id IN (SELECT doc_id FROM doc_groups WHERE grp IN (...))`); **dense** search
  masks the score vector before top-k. A chunk the caller cannot read never becomes a candidate, never
  reaches the reranker or the LLM, and cannot shift scores.
- Defence in depth: the retriever re-checks every hit and raises `AccessViolationError` (fail closed).
- The abstention message is identical whether a document does not exist or the caller cannot read it, so
  answers do not reveal that restricted documents exist.

## Why not post-filtering
Filtering after retrieval leaks through side channels (fewer results, latency, reranker scores), and with a
fixed k it silently drops recall for users with narrow access.

## Evidence
Property-based tests (random group sets x modes x rerank on/off) and an evaluation that re-asks every test
question as users without access (`ragintel eval acl`).
