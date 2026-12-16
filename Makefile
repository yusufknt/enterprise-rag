.PHONY: setup check test lint type corpus index serve eval eval-all report

setup:            ## Python 3.12 + dependencies via uv
	uv sync

check: lint type test   ## everything CI runs

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

type:
	uv run mypy src tests

test:
	uv run pytest

corpus:           ## download ~1,080 public documents (~240 MB) into data/raw
	uv run ragintel corpus fetch

index:            ## parse, chunk, scan and embed both indexes (structure-aware + fixed-size ablation)
	uv run ragintel ingest --chunker structure
	uv run ragintel ingest --chunker fixed

serve:            ## API + demo UI on http://127.0.0.1:8000
	uv run ragintel serve

eval-all:         ## full benchmark (needs LLM_PROVIDER=gemini; LLM calls are cached)
	uv run ragintel eval generate
	uv run ragintel eval runs --draft
	uv run ragintel eval qrels
	uv run ragintel eval finalize-runs
	uv run ragintel eval runs --index fixed --only dense --only hybrid+rerank
	uv run ragintel eval retrieval
	uv run ragintel eval chunking
	uv run ragintel eval tune
	uv run ragintel eval e2e
	uv run ragintel eval acl
	uv run ragintel eval redteam
	uv run ragintel eval report

report:
	uv run ragintel eval report
