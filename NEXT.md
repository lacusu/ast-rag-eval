# Next action

> Rewrite this single line at the end of EVERY session. Be specific enough that
> you can start work within five minutes of sitting down.

**Next:** retrieval is done (CHANGELOG 17) and the RQ3 margin is set (ES 0.02, D-017).
(1) Restore `validation/` (`git checkout -- validation/` and delete the four
`validation/*.budget*.jsonl`) and commit, so `manifest.jsonl` records a clean commit (~5 min).
(2) `caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_a --budgets 1000,2000,4000`
(~16–17 h, Mac idle), then pipeline_b (~16–17 h).
