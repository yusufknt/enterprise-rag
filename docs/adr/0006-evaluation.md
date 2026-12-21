# ADR-0006: Evaluation methodology

**Status:** accepted

## Decisions
- **Questions** are drafted per sampled chunk by an LLM, then must pass automatic gates (verbatim evidence
  span found in the chunk, standalone phrasing, length, de-duplication) and a separate critic call (>= 4/5
  on standalone clarity, answerability, correctness). Half are written as *paraphrases* that avoid the
  passage's wording, so the set does not favour BM25.
- **Unanswerable questions** (false premise, organisation-specific, missing detail) are kept only if no
  pooled passage is graded as answering them.
- **Relevance labels** use TREC-style pooling: the union of the top 10 of all six retrieval systems is
  graded 0/1/2 by the judge model; the source chunk is grade 2 by construction. This avoids rewarding only
  the system that produced the labels, and catches other chunks that also answer the question.
- **Dev/test split** (30/70, stratified by source and answerability). Thresholds (abstention gate) and model
  choices (reranker) are made on dev; test is reported.
- **Statistics**: 95% bootstrap CIs; paired randomization tests between systems on the same questions.
- **Judge ≠ generator**: answers come from `gemini-3.5-flash-lite`, grades from `gemini-3.1-flash-lite`;
  questions were drafted and critic-checked by `gemini-3.8-flash`.
- **Chunking ablation** uses an index-independent metric (does a retrieved chunk contain the evidence span?)
  because chunk ids differ between indexes.
- Every LLM call made while building or judging the benchmark is cached on disk, so re-running the numbers
  costs nothing and gives the same result.

## Limitations (stated in the report)
LLM-written questions are cleaner than real user queries; LLM judges have known biases (verbosity, position);
unjudged passages outside the pool count as non-relevant. `ragintel eval review` supports a human pass over
every question, and the report states how many were human-verified.
