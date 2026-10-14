# Pilot: retrieval-only, Pipeline B, after D-008/D-009 but before D-010

**Not the reported result.** Kept as evidence. `04_analyze.py` reads only
top-level `results/pipeline_*.jsonl`.

- **Run:** 2026-10-11 20:17–23:42, `03_run_benchmark.py --pipeline pipeline_b --retrieval-only`,
  2,000 seeded instances (1,999 with a non-empty pool) × k = 1, 3, 5, 10, 20.
  Includes `gold_coverage` (D-009) and the header fix (D-008).
- **Why superseded:** D-010 fixed two budget violations in the AST chunker.
  1. A single 93,000-character line (an embedded base64 PNG in
     tobagin/whakarere) became one 69,016-token chunk, giving prompts of up to
     70,037 tokens (2 instances, 4 records).
  2. Merged chunks exceeded 500 raw-text tokens (76 of 10,916 chunks in a
     200-instance check, max 548), because merging summed the parts and
     ignored the joining newlines.
- `summary.csv` and `fig_accuracy_vs_tokens.png` here are `04_analyze.py`
  output computed from this file together with the (still current)
  `results/pipeline_a.retrieval.jsonl`.
- **Timing caveat:** the run took 3 h 25 min against Pipeline A's 65 min. The
  machine was in use (audio playing; pace drifted from 2.9 to 12 s per
  instance), so `chunk_seconds` is not representative.
