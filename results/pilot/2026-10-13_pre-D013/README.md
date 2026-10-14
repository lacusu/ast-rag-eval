# Pilot: generation at matched budget, Pipeline A, before D-013

**Not the reported result.** Kept as evidence. `04_analyze.py` reads only
top-level `results/pipeline_*.jsonl`.

- **Run:** 2026-10-13, `03_run_benchmark.py --pipeline pipeline_a --budgets 1000,2000,4000 --limit 50`.
  Stopped by hand after 19 records (6 instances); Pipeline B never started.
- **Why superseded:** 2 of the 19 completions contain `<|im_end|>`. The model
  config's EOS is `<|endoftext|>`, so mlx-lm did not stop at the chat
  end-of-turn token: it decoded it as text, which put the marker into
  `generated`. (Their `gen_seconds`, 9.6 s and 14.6 s, come from long prompts,
  not from the leak: the post-fix re-run took 9.9 s and 14.8 s on the same items.) Fixed in D-013, and the pilot was re-run.
- **Still useful:** no empty completions. Median `gen_seconds` was 5.8 s per
  record, about 17–21 s per instance across the three budgets.
