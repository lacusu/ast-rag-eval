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
docs/DECISIONS.md       D-001..D-018 — every methodological choice and its reason
docs/PLAN.md            schedule, hour budget, descope ladder
src/                    the harness
scripts/                00 inspect · 01 throughput · 02 smoke · 03 run · 04 analyse · 05 chunk stats
tests/                  unit tests + tests/e2e/run_e2e.py (no model, no network)
results/                benchmark output — committed, it is the thesis evidence
validation/             dry-run artifacts — NOT results, never cite these
thesis/                 chapter drafts; targets in thesis/README.md
```

## Current state

- **D-002 is settled (2026-10-11): Option 1, reframed.** `context` is a
  pre-segmented pool (87% single def/class). The thesis claims re-chunking a
  supplied candidate pool, never repository-level chunking.
- Environment: `.venv` on Python 3.13 (3.14 is the system default; avoid it).
- D-003 measured (2026-10-11): run time is almost all prefill (~386 tok/s at
  3k tokens), so cost scales with prompt length, i.e. with k. The generation
  sweep was projected at ~31 h; ~33 h after D-014. Exact env: requirements.lock.txt (D-015).
- 2026-10-14 pre-generation audit (`docs/review/pre_generation_audit_2026-10-14.md`)
  led to D-014 (RepoBench-style prompt: real paths + imports), D-015 (provenance),
  D-016 (proposal departures) and D-017 (analysis fixes). All earlier retrieval
  results and the generation pilot are superseded (`results/pilot/2026-10-14_pre-D014/`).
- Retrieval: complete (2026-10-14, D-014 code; CHANGELOG 17). Generation: complete
  2026-10-16 (CHANGELOG 20). RQ3 margin set: ES 0.02 (D-017).

## Working rules

**Run order.** Retrieval first, generation second — they cost wildly different
machine time:
```
python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --retrieval-only            # k-sweep (secondary)
python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --retrieval-only --budgets  # D-011 (primary)
caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --budgets 1000,2000,4000
```
The script runs offline by default and logs provenance to `results/manifest.jsonl`
(D-015). In zsh, write commands out in full: a command held in a variable is not
word-split, so `$CMD args` fails with exit 127.

**Before any chunker change**, run `python tests/e2e/run_e2e.py --n 60 --corpus large`.
Ten seconds, no model needed, catches integration breakage.

**After a code freeze** (planned 1 November) only bug fixes are permitted.
Tuning `min_chunk_tokens` or `k_values` after the freeze invalidates the run.

**Every session ends with three writes**: a `docs/DECISIONS.md` entry for anything
decided, a `docs/CHANGELOG.md` entry for every change made (files, environment,
reverts, things noticed but left alone), and a rewritten `NEXT.md` naming the
next concrete action. Do not commit unless asked.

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
