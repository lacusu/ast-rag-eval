# Project context for Claude Code

MSc thesis harness: **Token-Efficient Code Generation — AST Parsing vs. Standard
RAG**. Submission 30 November 2026. Read `NEXT.md` first; it holds one line
saying what to do next.

## The one rule that governs everything

Exactly one component differs between Pipeline A and Pipeline B: the chunker.
Everything downstream consumes a `Chunk` and must not be able to tell which
chunker produced it. That isolation is the thesis claim, not a style preference.

- `src/chunkers/character.py` and `src/chunkers/ast_chunker.py` — the only files
  that may differ in behaviour between pipelines.
- `configs/base.yaml` holds everything that must NOT vary.
  `configs/pipeline_{a,b}.yaml` hold only a `chunker:` block.
- `tests/test_chunkers.py::test_pipeline_configs_share_the_same_token_budget`
  enforces this. **If it fails, that is a threat to the thesis, not a broken
  test.** Never "fix" it by loosening the assertion.
- Never add `if pipeline == ...` or branch on `Chunk.node_type` anywhere
  downstream of the chunkers. `node_type` is observational only.

## Layout

```
NEXT.md                 what to do next — update it at the end of every session
docs/ARCHITECTURE.md    the design, and the open questions in section 10
docs/DECISIONS.md       D-001..D-006 — every methodological choice and its reason
docs/PLAN.md            schedule, hour budget, descope ladder
src/                    the harness
scripts/                00 inspect · 01 throughput · 02 smoke · 03 run · 04 analyse
tests/                  unit tests + tests/e2e/run_e2e.py (no model, no network)
results/                benchmark output — committed, it is the thesis evidence
validation/             dry-run artifacts — NOT results, never cite these
thesis/                 chapter drafts; targets in thesis/README.md
```

## Current state

- **D-002 is unresolved and blocks everything.** Whether RepoBench's `context`
  field is a pre-segmented candidate pool or raw source decides what the
  experiment can claim. `python scripts/00_inspect_dataset.py --n 10` settles it.
  `src/data.py::context_snippets()` is an informed guess until then.
- D-003 (measured throughput) is not filled in yet.
- No benchmark has been run. `results/` is empty.

## Working rules

**Run order.** Retrieval first, generation second — they cost wildly different
machine time:
```
python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --retrieval-only
caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --k 1,5,20
```

**Before any chunker change**, run `python tests/e2e/run_e2e.py --n 60 --corpus large`.
Ten seconds, no model needed, catches integration breakage.

**After a code freeze** (planned 1 November) only bug fixes are permitted.
Tuning `min_chunk_tokens` or `k_values` after the freeze invalidates the run.

**Every session ends with two writes**: a `docs/DECISIONS.md` entry for anything
decided, and a rewritten `NEXT.md` naming the next concrete action.

## Conventions

- Python 3.10+, no second language, no web layer, no database.
- Local inference via `mlx-lm` on Apple Silicon. vLLM and AWQ do not run here —
  see D-001. The `openai` backend exists as a contingency only; using it
  supersedes D-001 and must be recorded.
- Token counts always come from the generator's own tokenizer (`src/tokens.py`).
- Retrieval EM strips all whitespace; generation metrics only collapse runs.
  These are deliberately different — see `src/metrics.py`.
- Headline analysis is accuracy vs **mean context tokens**, never vs k. See D-005:
  a matched-k reading reported the opposite of the truth in the dry run.

## What not to do

- Do not write the thesis prose. Restructuring what the author wrote, checking
  Results against `results/`, and flagging unsupported claims are fine.
  Drafting the Discussion is not.
- Do not cite anything in `validation/` as a result.
- Do not delete or rewrite history in `results/` — failed and pilot runs are
  evidence.
