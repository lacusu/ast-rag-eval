# Superseded by D-014/D-015: prompt and breadcrumb format (2026-10-14)

**Not the reported result.** Kept as evidence. `04_analyze.py` reads only
top-level `results/pipeline_*.jsonl`.

- **Contents:**
  - Retrieval-only k-sweep, A and B (2026-10-11/12, code D-008 to D-010).
  - Retrieval-only budget sweep, A and B (2026-10-12, D-011).
  - The 50-instance generation pilot at T = 1000/2000/4000, A and B
    (2026-10-13, after D-013), with the summaries and figure from those files.
- **Why superseded:** D-014 changes what is embedded and prompted:
  - breadcrumbs carry each snippet's real repository path instead of
    `context_{i}.py`;
  - the prompt adds the current file's path and `import_statement`.

  Retrieval rankings and every prompt change, so all of these were re-run.
  D-015 also adds fields to every record (`level`, `created_at`,
  `gold_snippet_index`, `n_snippets`; `raw` and `gen_tokens` for generation).
- **Still valid as evidence for:** D-005/D-011 (matched-k vs matched-budget
  reading), the determinism check (A's k-sweep re-run was identical to its pilot),
  and the throughput measurement used in the D-003 projection.
- **The 2026-10-14 audit** that led to this is in `docs/review/pre_generation_audit_2026-10-14.md`.
