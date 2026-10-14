# Pilot: retrieval-only, Pipeline A, before D-008 / D-009

**Not the reported result.** Kept as evidence, per the rule that pilot runs are
never deleted. `scripts/04_analyze.py` reads only top-level
`results/pipeline_*.jsonl`, so nothing in this folder is analysed.

- **Run:** 2026-10-11, started 18:02, `03_run_benchmark.py --pipeline pipeline_a --retrieval-only`,
  2,000 seeded instances × k = 1, 3, 5, 10, 20.
- **Code:** the commit before D-008/D-009, plus the uncommitted 2026-10-11 changes
  (D-007 chat template; this is irrelevant to retrieval-only runs).
- **Why superseded:** D-009 adds `gold_coverage` to every retrieval record,
  which this file lacks. The result files don't store retrieved texts, so the
  metric cannot be added afterwards. Pipeline A's chunker did not change: its
  `retrieval_em`, `context_tokens` and `prompt_tokens` values should match the
  re-run exactly, and comparing the two is a free determinism check.
- **Timing caveat:** `chunk_seconds` is inflated for part of the run, because
  analysis scripts ran on the same machine at the same time.
- **Pipeline B** was never run on the pre-D-008 chunker. Its queued run was
  cancelled before it started.
