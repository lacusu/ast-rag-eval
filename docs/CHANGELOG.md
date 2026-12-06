# Change log

Every change made to the repository or the working environment, per session,
newest first. Methodological decisions live in `DECISIONS.md`; this file
records what was changed, why, and what was deliberately not changed.

---

## 2026-10-27 (26): Index backend named honestly; Methodology 3.1-3.2.4 drafted

**Changed:** `configs/base.yaml` `index.backend` from `chroma` to `memory`; added
`src/index.py::build_index` and wired `src/runner.py` and
`scripts/02_smoke_test.py` to it. Behaviour is unchanged - `memory` returns the
same `InMemoryIndex` every reported run used - so no result is affected. An
unknown backend now raises instead of being ignored. Recorded as D-019; this
closes the "noticed, not changed" item from CHANGELOG 25.

**Verified:** factory returns `InMemoryIndex` under the committed config and
rejects an unknown value; `tests/e2e/run_e2e.py --n 20 --corpus large` passes
through the real runner including resume and the budget sweep; 32 unit tests
pass in the sandbox (three modules skipped there for want of `pytest`).
Re-run `pytest tests/ -q` in the venv to confirm the full suite.

**Added:** `thesis/chapters/03_methodology.md` sections 3.1 to 3.2.4 (1,717
words), `thesis/outlines/03_methodology_outline.md`, `thesis/STRUCTURE.md`
(audit against the official LJMU sources), `thesis/CITATIONS.md`,
`thesis/scripts/check_citations.py`, and the pandoc build pipeline under `thesis/`.

**Open:** four `[@PLACEHOLDER*]` citations in Chapter 3 await real Mendeley keys.

---

## 2026-10-24 (25): Beginner onboarding guide

**Added:** `docs/ONBOARDING.md`, a plain-English guide for a junior reader: concepts,
one instance traced through `src/runner.py`, a repository map, the tech stack, D-001..D-018
in one line each, current status, and a glossary. Numbers are quoted from `results/` only;
nothing from `validation/`. No code, config or results changed.

**Not verified:** the RQ wording (taken from repo sources, not the proposal PDF) and
Qwen's 32k context window (taken from D-010, not the model card).

**Noticed, not changed:** `configs/base.yaml` sets `index.backend: chroma`, but
`src/runner.py:128` always uses `InMemoryIndex` (see also CHANGELOG 23).

---

## 2026-10-21 (24): Reproducibility spot-check

**What was run:** the first 25 instances of the sample, both pipelines, budget retrieval
(500-4000) and generation (1000/2000/4000), re-run with `src.runner.run` from commit
`3fe2175` into scratch files (not `results/`; no manifest line), offline, same cache.
Started 2026-10-17 ~06:30, ~25 min.

**Result: identical.** 400 records (125 + 125 retrieval, 75 + 75 generation), every field
except timings matched `results/`: retrieval EM, gold coverage, token counts, chunk
counts, `generated`, `raw`, `gen_tokens`, metrics. Chunking, embedding, exact search,
budget selection and greedy MLX decoding are deterministic on this machine.

**Also checked:** after the analysis refactor (`f6f8d60`, CHANGELOG 23),
`scripts/04_analyze.py` prints exactly the same output as before it. `pytest tests` 76 passed.

**Re-verified 2026-10-21 (separate session, after CHANGELOG 23):** the scratch run completed
(log ends 25/25 on the last pass); an independent field-by-field comparison found all 400
keys in `results/` and no difference outside `chunk_seconds`/`gen_seconds`. No re-run needed:
`git diff 3fe2175 HEAD` is empty on the run path (runner, chunkers, embed, index, generate,
data, tokens, metrics, config, configs, `03_run_benchmark.py`); CHANGELOG 23 touched analysis only.
It also covers the manifest showing 2-7 dirty files at `170a81b` when generation ran: clean
committed code reproduces the records. Re-run only if that diff stops being empty.

**Limits:** same machine, same environment; says nothing about another Mac, other
package versions or another GPU. The scratch script and log stay in the session
scratchpad and are not evidence.

---

## 2026-10-21 (23): Analysis pairing moved behind tests

No behaviour change. Every paired test runs on frames aligned by instance; that
alignment had no tests, and a pairing error would report a different comparison
without raising.

**Added**
- `src/analysis.py`: `load`, `align`, `paired_at` (k-sweep), `matched_budget_pairs`
  (D-011), `reduced_budget_pairs` (RQ3 B@T vs A@2T, and with `full == reduced` the
  D-018 within-pipeline control). Moved verbatim in behaviour from the script.
- `tests/test_analysis.py`, 14 tests: pairs never cross budgets or swap pipelines;
  the difference is b - a, i.e. B@T - A@2T for RQ3; a T without a 2T is skipped;
  only instances present on both sides are kept; an instance missing a metric on
  one side is dropped; full beats retrieval-only on a shared key; torn line skipped;
  `manifest.jsonl` not read as results.

**Changed**
- `scripts/04_analyze.py`: `load`, `_align`, `_paired` and the inline pair building
  removed; it now calls `src/analysis.py`. Formatting and statistics unchanged.

**Verification**
- `04_analyze.py` run before and after on a scratch copy of the `pipeline_*.jsonl`
  files: stdout (144 lines), `summary.csv` and `summary_budget.csv` byte-identical.
  `results/` itself was not written.
- `pytest` — 76 passed (62 before + 14).
- Mutation check: swapping the two sides in `reduced_budget_pairs` fails 3 tests.

**Not done**
- No DECISIONS entry: no methodological choice was made.
- Noticed, not changed (code produced the results; spot-check pending): the
  `breadcrumbs` flag is passed separately to the chunker, index, prompt builder and
  two token counts in `runner.py`; the k/budget selection is an inline branch in the
  runner loop; generators expose `last_raw`/`last_stats` as side attributes read
  with `getattr`; `ChromaIndex` has no caller since D-002; `runner.py` reads the AST
  chunker's counters via `hasattr` (logging only).

---

## 2026-10-17 (22): Full-sample chunk-statistics table

**Added**
- `scripts/05_chunk_stats.py`: chunks every instance exactly as the runner does (same
  sample, paths, config; skips the same empty instance) and summarises both pipelines.
  Offline, no model, ~5 min. `--limit` prints only and saves nothing.
- `results/chunk_stats.csv` (one row per pipeline) and `results/chunk_stats.json`
  (plus node-type counts and B's chunker counters).
- README run order step 5; CLAUDE.md script list.

**Findings (1,999 instances, 22,123 snippets)**
- Chunks: A 67,207, B 118,638 (33.6 vs 59.3 per instance, matching the result files).
  Mean chunk 355 vs 200 tokens; median 426 vs 158.
- Pool size almost equal: 11,923 vs 11,889 tokens per instance (A's 50-token overlap
  vs B's breadcrumbs on more chunks roughly cancel).
- Syntactic validity (D-017 indent fix): A 0.481, B 0.768.
- Snippets producing more than one chunk: A 0.359, B 0.363; gold snippet: 0.376 vs 0.383.
- B node types: function_definition 33,693, merged 30,878, expression_statement 14,251,
  if_statement 10,701, decorated_definition 8,129, class_definition 5,062,
  string_content:split 3,409, ...
- B counters: 0 parse failures, 88 empty sources, 12 error trees.
- Rendered chunks reach 522 (A) / 537 (B) tokens because `n_tokens` includes the
  breadcrumb line. Bodies alone: max 499 / 500, 0 over the 500 limit in either pipeline.

**Noticed, not changed**
- B's validity is 0.768, not near 1.0. Expected sources: merged sibling statements, the
  line-split fallback (`*:split`), and bodies of split blocks. Not investigated further.
- The first full run counted 2,000 instances (the runner uses 1,999); fixed before saving.

**Verification:** per-instance chunk counts equal the runner's `n_chunks` means. Nothing committed.

---

## 2026-10-17 (21): Within-pipeline RQ3 control (D-018)

**Changed**
- `scripts/04_analyze.py`: `_noninferiority` takes a `title`; the RQ3 block now also runs
  A@T vs A@2T and B@T vs B@2T with the same margin and alpha. The token-ratio lines print
  before the non-inferiority blocks.
- `results/summary_budget.csv`, `summary.csv`, figure regenerated (unchanged numbers).

**Output:** A@1000 vs A@2000 not shown (-0.018, lower95 -0.026); A@2000 vs A@4000
non-inferior (-0.003). B@1000 vs B@2000 non-inferior (-0.010, lower95 -0.017);
B@2000 vs B@4000 non-inferior (-0.006).

**Verification:** `pytest tests` 62 passed. Nothing committed.

---

## 2026-10-16 (20): Generation complete; full analysis

**Results**
- `results/pipeline_b.budget.jsonl` finished 2026-10-16 09:32 (~17.9 h). Both generation files:
  5,997 records, all keys distinct, `raw` on every record, no end-marker leakage, 0 over budget.
  B chunker counters unchanged (0 / 88 / 12). No errors in either log.
- `scripts/04_analyze.py` rerun: `results/summary_budget.csv`, `summary.csv`, figure updated.

**Findings (for the author to interpret; not thesis prose)**
- Matched budget, generation: no significant B - A difference at any budget, ES or EM
  (ES diffs +0.005, -0.003, -0.000; all p_holm >= 0.54). Same on unsaturated instances.
- Matched budget, retrieval: B ahead at T = 1000-4000 (unchanged from CHANGELOG 17).
- RQ3 non-inferiority (ES, margin 0.02, D-017): B@2000 vs A@4000 NON-INFERIOR
  (diff -0.006, lower95 -0.014, p_holm < 0.0002). B@1000 vs A@2000 not shown
  (diff -0.013, lower95 -0.021, p_holm 0.038).
- **Flag for interpretation (computed in scratch, not in the script):** the same test within
  one pipeline gives A@2000 vs A@4000 non-inferior too (diff -0.003, lower95 -0.009), and
  A@1000 vs A@2000 not shown (diff -0.018). So the passing pair mostly reflects ES flattening
  above 2,000 tokens for both pipelines, not something specific to B. At 1000 vs 2000, B's
  loss from halving (-0.010 within B) is smaller than A's (-0.018).

**Not done:** nothing committed. Adding the within-pipeline control to `04_analyze.py`
is the author's call.

---

## 2026-10-14 (19): Generation started

- The author committed (`170a81b`) and pushed. Untracked: `.envrc` and the proposal PDF
  (kept out of the repo on purpose); the manifest records them as 2 dirty files.
- Started ~21:58: `caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_a
  --budgets 1000,2000,4000`, chained to the same for pipeline_b. Logs: scratchpad
  `gen_a.log`, `gen_b.log`. Projected ~16-17 h each.
- First records checked: `raw` and `gen_tokens` present, no end-marker leakage, offline.
- Stopped the two stale watcher loops (see 17) earlier in the session.
- 2026-10-15 ~15:40: pipeline_a finished, 5,997 records (1,999 x 3), all keys distinct, `raw`
  stored on every record, no end-marker leakage, no errors (~17.7 h). pipeline_b started automatically.

---

## 2026-10-14 (18): RQ3 non-inferiority margin set (D-017)

**Decision:** the author set the RQ3 margin: ES (Eq. 2), 0.02 absolute, one-sided
alpha 0.025, Holm across the two B@T vs A@2T pairs. Recorded in D-017 with its
reason and the note that the superseded pilot had been seen.

**Changed**
- `src/stats.py`: `noninferiority()`, a one-sided paired-bootstrap test against a margin.
- `scripts/04_analyze.py`: `NI_MARGIN_ES = 0.02`, `NI_ALPHA = 0.025`; the RQ3 block
  prints a non-inferiority verdict per pair once generation results exist.
- `tests/test_stats.py`: two tests (passes inside the margin, fails outside).

**Verification:** `pytest tests` 62 passed. The RQ3 code path was exercised on the
superseded pilot generation records (code check only, not evidence). e2e clean; it
does not reach the budget section.

**Not done:** `validation/` still dirty from e2e runs (see 17). Nothing committed.

---

## 2026-10-14 (17): Retrieval re-run complete (D-014 code); analysis

**Results** (all four files written by the D-014 code, offline, dataset `8a7cf0c8`)
- `results/pipeline_{a,b}.retrieval.jsonl` and `results/pipeline_{a,b}.budget.retrieval.jsonl`:
  9,995 records each (1,999 instances x 5), every record carries the D-015 fields,
  0 records over budget. `results/manifest.jsonl` has 4 entries, all at commit
  `9da2195` with 35-41 uncommitted files: these retrieval results are tied to the
  config and snapshots, but not to an exact code version.
- Chunker counters (B): 0 parse failures, 88 empty sources, 12 trees with syntax errors.
- `scripts/04_analyze.py` -> `results/summary_budget.csv`, `summary.csv`, figure.

**Findings (matched budget, Holm across budgets)**
- Retrieval EM, B - A: +0.001 (T=500, n.s.), +0.011, +0.011, +0.012, +0.016
  (T=1000-4000, p_holm <= 0.031). Gold coverage: same pattern, p_holm <= 0.010.
  Before D-014 only coverage at T=3000 survived Holm.
- The absolute numbers moved little (each cell within 0.007 of the pre-D-014 run);
  A lost slightly more than B, which widened the gap past significance. The
  effect is still small (1-1.5 points; 1.5-3.2 points on unsaturated instances).
- Unsaturated only: B ahead at T=1000-4000, p_holm <= 0.004.
- RQ3 on retrieval: B@T vs A@2T, B is 6-8 points lower on EM, 11-13 on coverage,
  using 42-54% of A's context tokens. Retrieval does not show non-inferiority;
  the RQ3 test proper is on generation.
- k-sweep (secondary) unchanged in direction: A ahead at matched k (D-005).

**Changed**
- `scripts/04_analyze.py`: `fmt_p` prints exact p below 1e-4 as `<0.0001`; McNemar p
  values now go through it (they printed `0.0000`). Display only.

**Verification:** `pytest tests` 60 passed; e2e `--n 60 --corpus large` clean.

**Environment:** stopped two stale background watcher loops left over from the D-014 prompt
experiment. They waited on `pgrep -f prompt_variant_test`, which matched their own command line,
so they never exited. No benchmark process was affected.

**Not done**
- The e2e run rewrote six tracked files in `validation/` and created four
  `validation/*.budget*.jsonl`. Restoring them (`git checkout -- validation/`, delete
  the four) was blocked by the permission classifier; left for the author.
- Nothing committed.

---

## 2026-10-14 (16): Audit adopted: D-014 to D-017; retrieval re-run

**Decisions:** the author adopted all audit items. D-014 (prompt/paths),
D-015 (provenance), D-016 (proposal departures), D-017 (analysis fixes).

**Code**
- `src/data.py`: `context_paths(row)`.
- `src/generate.py`: `current_file()`; `build_prompt(..., file_path, imports)`.
  All backends set `last_raw`; MLX resets `last_stats` per call.
- `src/runner.py`: chunks under real paths (placeholder fallback); tags
  `meta["snippet_index"]`; gold coverage matches on that index; prompt gets the
  file path and imports. Records add `level`, `created_at`,
  `gold_snippet_index` and `n_snippets`, and for generation `raw` and
  `gen_tokens`. Logs the three chunker counters.
- `src/chunkers/ast_chunker.py`: counters only (`parse_failures`,
  `empty_sources`, `error_trees`). Chunk output unchanged; e2e was run.
- `src/chunkstats.py`: `_restore_first_line_indent` before the validity parse.
- `src/metrics.py`: ES docstring corrected; `edit_similarity_repobench` added.
- `src/manifest.py` (new). `scripts/03_run_benchmark.py`: offline by default,
  `--online`, and appends `results/manifest.jsonl`.
- `scripts/04_analyze.py`: budget section rewritten. It adds `saturated`, TER
  and per-1k columns, `es_repobench`, an unsaturated-only family and an RQ3
  family (B@T vs A@2T), all Holm-adjusted. `fmt_p` prints bootstrap p = 0 as a
  bound; `N_BOOT` = 5000 everywhere. Fixed during dry-run: a pair where only one
  side had generation results printed NaN.
- `scripts/02_smoke_test.py`: same path and prompt handling as the runner.
- `scripts/01_measure_throughput.py`: closing note points to the budget-based
  projection.
- `requirements.lock.txt` (new, `pip freeze`, 137 packages).

**Tests:** `pytest` 60 passed (+2 generate, +1 data, +2 metrics/chunkstats,
parity test extended). `tests/e2e/fakes.py`: `_Node.has_error` and
`rapidfuzz.fuzz.ratio` added to the fakes. `tests/e2e/corpus.py`: large
instances carry paths (two snippets share one, on purpose) and an
`import_statement`. e2e was clean on the `mixed` and `large` corpora;
`validation/` restored each time.

**Real-model check:** 2 instances at T = 1,000 (scratchpad output). Every new
field was populated, and instance 1 went from a miss to an exact match.

**Results:** every previous top-level result file was moved to
`results/pilot/2026-10-14_pre-D014/`, with a README.

**Runs:** retrieval re-run, all four sweeps in sequence (A k, B k, A budgets,
B budgets), offline, ~1.4 s per instance. The first launch failed with exit 127
because zsh does not word-split `$R`; nothing ran. It was relaunched with the
commands written out, and the pitfall is noted in CLAUDE.md.

**Docs:** README (run order, offline/provenance, fairness, descoping),
ARCHITECTURE (§2, §5, §6, §7, §8, §10 rewritten, §11, §12), CLAUDE.md, the
methodology chapter's source pointer, and the audit status.

---

## 2026-10-14 (15): Pre-generation audit against the proposal

- The author asked for a full audit before the generation run and added the
  proposal as `docs/ResearchProposal_VoDucHuy.pdf`. Its text was extracted with
  `pypdf`, installed into the scratchpad only, not the project venv.
- Findings are in `docs/review/pre_generation_audit_2026-10-14.md`: 4 that must
  be decided before generation (A1–A4), 8 analysis/reporting fixes (B1–B8),
  stale docs (C), and 9 proposal departures (D), 5 of them unrecorded.
- Scratch experiment, not evidence: a RepoBench-style prompt (imports + paths)
  on 50 pilot instances at T = 2,000 raised ES by 0.10 (A) and 0.06 (B). Output is
  in the scratchpad (`prompt_variant.jsonl`); `results/` was not touched.
- Verified: the 88 "parse failures" are empty snippets (tree-sitter flags only
  12 trees with errors); the HF and MLX tokenizers are identical; offline mode
  works from the cache.
- No code changed. Awaiting the author's decisions.

---

## 2026-10-13 (14): Generation pilot complete

- `results/pipeline_{a,b}.budget.jsonl`: 150 records each (50 instances ×
  T = 1000/2000/4000), unique keys, 0 leaked end markers, 0 empty completions,
  no errors in either log. These records are the first 50 instances of the
  full run, which will resume past them.
- Speed: B took 28.1 s per instance end-to-end. The full run is re-estimated
  at ~31 h (28–35 h), recorded under D-003.
- Pilot accuracy (n = 50, descriptive only): generation EM A 0.04/0.10/0.10,
  B 0.06/0.10/0.12; ES A 0.31/0.35/0.39, B 0.33/0.37/0.40 at T = 1000/2000/4000.
  Absolute EM is low. Flagged to the author, not acted on.

---

## 2026-10-13 (13): Generation pilot; end-of-turn bug fixed (D-013)

- Started the 50-instance generation pilot (A then B, budgets 1000/2000/4000).
- Inspected the first 15–19 A records. Completions are real single lines with
  no empties; EM was 0 on all of them, but the misses look like plausible
  alternative lines, not a format bug. Indentation does not matter, because
  `_norm` collapses and strips whitespace.
- **Bug:** 2 of 19 completions contained `<|im_end|>`. See D-013. The pilot was
  stopped by hand (`pkill`; the background task reported exit 144, as
  expected) before B started.
- `src/generate.py`: `_END_MARKERS` and `_cut_at_end_marker`; streaming breaks
  on a marker; `_first_code_line` cuts at it. `tests/test_generate.py`: 2
  tests. `pytest`: 56 passed. e2e clean; `validation/` restored as before.
- The stopped pilot's 19 records were moved to
  `results/pilot/2026-10-13_pre-D013/` with a README.
- Pilot re-started with the fix. First 15 A records: 0 leaks, 0 empty, and the
  previously leaking instance now gives clean lines. Correction to D-013's
  first draft: the leaked records were slow because of long prompts, not the
  leak (the re-run times are the same), and D-013 was amended.
- The re-run was stopped by accident (by the user) after 119 records (~40
  instances of A). The last line was intact and all keys unique. Resumed with
  the same command; resume skips the completed keys.

---

## 2026-10-13 (12): D-011 defaults confirmed; Holm correction (D-012)

- Author confirmed: stop rule, generation budgets 1000/2000/4000, Holm.
- `src/stats.py`: `holm(p_values)`. `tests/test_stats.py`: 2 tests (pytest
  imported). `pytest`: 54 passed.
- `scripts/04_analyze.py`: budget paired tests now collect results first and
  print `p_holm` beside raw p, for retrieval EM, coverage, generation ES and
  generation EM. Re-run on `results/` (outputs regenerated). The generation
  branch was dry-run on a scratchpad copy of the e2e output.
- e2e clean. `validation/` restored and the new budget files removed, as before.

---

## 2026-10-13 (11): Generation time estimate for the budget sweep

- Projected from the budget retrieval files' `prompt_tokens`: ~13.5 h per
  pipeline, ~27 h total (range ~23–32 h, idle machine). Recorded under D-003.
- Checked `src/data.py::load_instances`: `--limit N` takes the first N
  instances of the same seeded shuffle, so a short `--limit` pilot writes
  records the full run then resumes past. Nothing is wasted.
- Memory: the user wants a time estimate with every suggested next step.

---

## 2026-10-12 (10): Budget retrieval results (D-011)

**Runs completed**
- `--retrieval-only --budgets` (T = 500/1000/2000/3000/4000): A 21:07–22:05
  (58 min), B 22:05–23:11 (66 min). 9,995 records each, unique keys, 0 over
  budget; max `prompt_tokens` A 6,547, B 6,706. B: 88 parse failures (unchanged).
- **Consistency check on real data:** every budget record whose chunk count m
  is also a k value matches the k = m k-sweep record exactly (context_tokens,
  retrieval_em, gold_coverage). A 3,421, B 3,078 shared cases, 0 mismatches.
- `04_analyze.py` was re-run. It wrote `results/summary_budget.csv` and
  regenerated `summary.csv` and the figure.

**Results (descriptive summary; the tables are in the files)**
- At matched budget, B's lead is small: EM diff(B-A) is +0.000, +0.007,
  +0.007, +0.009, +0.011 at T = 500…4000. McNemar p = 1.0, 0.12, 0.13, 0.057,
  0.017. Gold-coverage diff is −0.004 (p 0.26) at T = 500 and +0.008 to +0.012
  (p 0.008–0.030) at T = 1000–4000.
- This is much smaller than the 2–4 points that interpolating the k-sweep
  suggested (CHANGELOG (8)). The interpolation over-stated B's advantage.
- Fill: A uses 75–81% of the budget, B 69–80%. At T = 500, B's fill is lower
  (0.69) and its `empty` rate is 4.4% vs A's 0.7%. Rendered B chunks (500 raw
  tokens plus a longer breadcrumb) more often fail to fit at all.
- Both pipelines score higher under the budget rule than at a k with similar
  mean tokens (e.g. A: T = 2000 gives EM 0.320 at 1,570 tokens; k = 5 gives
  0.285 at 1,645 tokens). The budget adapts the chunk count per instance.
  Noted only; not investigated.

**Not decided (flagged to the author)**
- No multiple-comparison correction across the 5 budgets. Under Holm, only
  the T = 3000 coverage test stays below 0.05.

---

## 2026-10-12 (9): Matched-token-budget sweep (D-011)

**Decision:** D-011, Option 1. The author approved it; the last-chunk rule (stop)
and the budgets are Claude's defaults, recorded there as open to change.

**Code**
- `src/index.py`: `select_within_budget(token_counts, budget)`.
- `src/runner.py`: `run(..., budgets=...)` runs the budget sweep. One full
  ranking per instance serves every budget. `results_path(..., budget=True)`
  gives `*.budget[.retrieval].jsonl`; keys end `|t<T>`; records carry `budget`
  and `n_retrieved` instead of `k`.
- `scripts/03_run_benchmark.py`: `--budgets [LIST]`. Bare means the config
  list; it cannot be combined with `--k`.
- `CLAUDE.md`: run order now shows the budget sweep; generation runs at budgets, not k.
- `scripts/04_analyze.py`: the PRIMARY section is a budget summary (`fill`,
  `empty`, `n_retrieved`, EM, coverage, and generation when present) plus
  paired tests per budget, written to `results/summary_budget.csv`. The figure
  overlays the budget points as dashed lines. The k-sweep tables are now
  labelled SECONDARY, and budget rows are kept out of them (k cast back to int).
- `configs/base.yaml`: `retrieval.budgets: [500, 1000, 2000, 3000, 4000]`.
  Same file for both pipelines, so the budget-parity test still applies.
- `tests/test_index.py` (new, 5 tests). `pytest`: 52 passed.
- `tests/e2e/run_e2e.py`: phase [3b] runs the budget sweep for both modes and
  checks (a) no record exceeds its budget, (b) resume adds nothing, and (c) a
  budget record with m chunks equals the k-sweep record at k = m (60 and 224
  shared prefixes). Budget rows are excluded from the k-sweep summary.
- e2e ran clean before and after. `validation/` was restored with
  `git checkout`. The four new `validation/pipeline_*.budget*.jsonl` files
  the e2e run creates were deleted, so `validation/` is unchanged from the
  commit; future e2e runs will recreate them.
- `04_analyze.py` was dry-run against a scratchpad copy of the e2e output,
  not against `results/`.

**Runs started**
- 2026-10-12: budget retrieval-only, A then B (`--retrieval-only --budgets`),
  in the background under `caffeinate`.

---

## 2026-10-12 (8): Pipeline B retrieval re-run (D-010 code); analysis

**Run completed**
- `03_run_benchmark.py --pipeline pipeline_b --retrieval-only`, 2026-10-12
  ~23:46–00:51 (65 min, ~1.95 s/instance). 9,995 records, all with
  `gold_coverage`. 88 chunker parse failures (same count as before D-010).
- Log contains one tokenizer warning ("37400 > 32768 ... indexing errors").
  It comes from counting tokens of a whole source file, not from a model
  input: max `prompt_tokens` across the file is 11,221 (A: 11,815). No errors.
- Superseded B files are in `results/pilot/2026-10-11_pre-D010/` with a README.

**Analysis** (`04_analyze.py`, regenerated `results/summary.csv` and
`results/fig_accuracy_vs_tokens.png`)
- D-010 left B's accuracy unchanged to three decimals at every k; mean
  context tokens fell slightly (k = 20: 3,725 → 3,669).
- At matched k, A beats B on retrieval EM and gold coverage at every k
  (McNemar p < 0.02). This is the matched-k reading D-005 warns against.
- Descriptive only, not a test: interpolating A's curve to B's token levels,
  B leads by 2–4 points of EM at k = 3–20 (e.g. k = 5, 1,164 tokens: B 0.261
  vs A 0.234). At k = 1, B's 259 tokens lies below A's lowest point (349), so
  that interpolation is a clamp, not an estimate.
- Full-sample mean `prompt_tokens` (k = 1/5/20): A 1,168 / 2,466 / 6,158;
  B 1,078 / 1,984 / 4,494. Within ~3% of the 40-instance figures in D-003, so
  the ~30 h generation projection stands.

**Not changed**
- `04_analyze.py` still has no matched-token-budget test. Waiting on the
  author's decision (see NEXT.md).

---

## 2026-10-12 (7): Retrieval results; chunk budget fixed (D-010); B re-run

**Runs completed**
- Retrieval-only re-run, both pipelines (D-008 + D-009 code), 2026-10-11:
  A 19:11–20:17 (65 min), B 20:17–23:42 (3 h 25 min). 9,995 records each.
  B's pace drifted from 2.9 to 12 s per instance while the machine was in use
  (`pmset` log shows audio).
- **Determinism check passed:** A's re-run matches the pre-D-008 pilot exactly on
  all 9,995 records (retrieval_em, context_tokens, prompt_tokens, n_chunks).
- Every record in both files has `gold_coverage`. B reported 88 chunker parse
  failures (fallback path).

**Problems found in those results, and fixed (D-010)**
- A k = 20 prompt of 70,037 tokens: a base64 PNG on one 93k-character line
  became a 69,016-token chunk. `_split_lines` now cuts over-long lines by
  tokens (`_split_long_line`).
- B's merged chunks exceeded 500 raw tokens (76 per 200 instances, max 548);
  `_merge_small` now measures the joined text. Pipeline A never exceeded it.
- Two tests added (`test_merge_counts_the_joining_newlines`,
  `test_single_line_over_budget_is_cut_by_tokens`). `pytest`: 47 passed. e2e
  was run before and after the change; clean both times, `validation/`
  restored each time.

**Files changed**
- `src/chunkers/ast_chunker.py`: `_split_long_line()` added; `_split_lines()`
  uses it; `_merge_small()` checks the joined text and no longer keeps
  `buf_tokens`.
- `tests/test_chunkers.py`: the two tests above, plus a `CharCounter` stand-in.
- `docs/DECISIONS.md`: D-010.

**Results moved (not deleted)**
- `results/pipeline_b.retrieval.jsonl`, `results/summary.csv` and
  `results/fig_accuracy_vs_tokens.png` moved to `results/pilot/2026-10-11_pre-D010/`
  with a README.

**Running**
- Pipeline B retrieval-only re-run on the D-010 chunker, started about 00:05 on
  2026-10-12.

**Noticed, not changed: the analysis script's paired tests compare at matched k.**
- `04_analyze.py`'s paired tests (McNemar, bootstrap) pair instances at the same
  k. D-005 says the headline is accuracy against mean context tokens, and B
  uses 25–30% fewer context tokens than A at every k. In the superseded run,
  matched-k tests favoured A at every k (p < 0.02), while interpolating A's
  curve to B's token levels put B ahead by 1–4 points (descriptive only, no
  test). There is no matched-budget statistical test yet. That's a
  methodology decision for the author.

---

## 2026-10-11 (6): Chunker header fix (D-008), coverage metric (D-009), retrieval re-run

**Decisions**
- D-008: the AST chunker keeps the header of oversized definitions. The author
  chose "fix now" over "leave and document".
- D-009: `gold_coverage` added to retrieval records alongside EM. The author
  chose this over restricting to small golds or leaving EM as is.
- The pre-fix Pipeline B run was skipped, at the author's choice.

**Files changed**
- `src/chunkers/ast_chunker.py`: new `_descend()` keeps the header verbatim and
  descends into the body only; `_collect()` takes an optional `children` list;
  `_node_name()` resolves `decorated_definition` to its inner definition's name.
- `src/metrics.py`: new `gold_line_coverage()`.
- `src/runner.py`: new `snippet_path(i)` replaces the inline
  `f"context_{i}.py"`; each record gains `gold_coverage`.
- `scripts/04_analyze.py`: the summary gains `gold_coverage` / `gold_full`;
  paired bootstrap and McNemar tests on coverage. Skipped when the column is
  absent, as in pilot files.
- `scripts/02_smoke_test.py`: uses `snippet_path`, prints gold coverage.
- `tests/test_chunkers.py`: 5 tests that run the real tree-sitter in a
  subprocess. 4 of them fail on the old chunker.
- `tests/test_metrics.py`: 5 tests for coverage, including the split-gold case
  where EM is 0 and coverage is 1.
- `docs/DECISIONS.md`: D-008, D-009.
- `docs/review/ast_chunks_sample.md`: note that F1 is fixed. The sample itself
  still shows the pre-fix chunks.

**How it was done**
- The fix was developed and tested in a scratch copy of the repo, so the
  in-flight run kept loading unchanged code. It was copied in only after the
  pilot A run had exited. Exactly 7 files differed, all listed above.
- The queued pre-fix B run was cancelled by killing its loop shell (PID 43265)
  before B started. A's process carried on and finished normally. The
  "background command failed" notice from that kill is expected.

**Results moved (not deleted)**
- `results/pipeline_a.retrieval.jsonl` (pilot, 9,995 records, 1,999 instances,
  1 h 07 min) moved to `results/pilot/2026-10-11_pre-D008-D009/` with a README.
  It lacks `gold_coverage`. A's chunker did not change, so its EM and token
  columns should match the re-run exactly: a free determinism check.

**Verification**
- `pytest tests`: 45 passed. `run_e2e.py --n 60 --corpus large`: clean (its
  `validation/` rewrites restored). Stub smoke test: both pipelines run; B's
  bare `block`/`expression_statement` fragments are gone.
- Before/after chunk statistics over 200 instances are recorded in D-008.

**Running**
- Retrieval-only for pipeline_a then pipeline_b, started about 19:13. Expected
  about 2 h 15 min in total, at the pilot's pace.

**Mistake and its effect**
- While the pilot A run was in progress, my analysis scripts competed for the
  CPU and slowed it from ~1.5 to ~2.5 s per instance. Results are unaffected,
  but the pilot's `chunk_seconds` is inflated. Noted in the pilot README.

**Noticed, not changed**
- `tests/test_generate.py` installs the e2e fakes into `sys.modules` for the
  whole pytest session, so any test in the suite that wants a real library gets
  the fake. Worked around with a subprocess, not fixed.
- The fake tree-sitter's tree shape differs from the real one, so the e2e
  check cannot validate the AST chunker's tree walk. Worth a sentence in the
  Methodology's validation section.
- D-008 residuals: nodes without a block body still drop anonymous tokens;
  slight budget overshoot from breadcrumbs.

---

## 2026-10-11 (5): Retrieval run started; AST chunk review exposes a chunker bug

**Runs**
- Retrieval-only runs started in the background, pipeline_a then pipeline_b,
  under `caffeinate -dims`. Output goes to `results/pipeline_{a,b}.retrieval.jsonl`;
  logs are in the session scratchpad. Pace is about 1.5–1.8 s per instance,
  roughly 50–60 min per pipeline.

**Files added**
- `docs/review/ast_chunks_sample.md`: 20 Pipeline B chunks for manual review
  (10 random, 10 from fragment types), from the first 200 seeded instances, with
  a review checkbox for each. The generator script is in the session scratchpad,
  not the repo.

**Found (recorded in the review file, nothing changed in code)**
- **F1, a bug against the documented design:** oversized def/class nodes lose
  their header. `ast_chunker.py:111-113` promises to keep the header line;
  `_collect` instead emits name, parameters and superclasses as separate
  fragments and drops the `def`/`class` keywords. Affects 37.7% of snippets,
  which produce 88% of B's chunks. 258 chunks are bare fragments, and 1,039
  merged chunks begin with one.
- F2: line 1 of a nested node is flush-left while the rest stays indented.
  Cosmetic.
- F3: 22.8% of chunks are below `min_chunk_tokens`. Merging only joins
  adjacent small siblings.
- F4: the runner passes placeholder paths (`context_{i}.py`) to both chunkers,
  although the real `path` is available.
- My first sampling attempt drew only from rare node types, and my first parse
  check misjudged nested blocks. Both were corrected before the file was
  written; the file explains the caveats.

**Consequence for the running job**
- The pipeline_b retrieval run now in progress uses the chunker with F1. If
  F1 is fixed, B's retrieval has to be re-run. The runner resumes by key from
  the same output path, so a re-run needs a different output file, or the
  current one moved aside. Either way the current file is kept as pilot
  evidence.

---

## 2026-10-11 (4): Smoke test, Gate G1 met

**Decisions**
- D-007: the MLX prompt is wrapped in the tokenizer's chat template.

**Bugs found by the smoke test, and fixed**
1. `scripts/02_smoke_test.py` never used the stub. `base.yaml` sets
   `backend: mlx`, and the script only ever forced mlx when `--real` was passed.
   It now sets `"mlx" if args.real else "stub"`.
2. `src/generate.py`: the raw prompt made the Instruct model output chat
   control tokens instead of code. Added `MLXGenerator._apply_chat_template()`,
   which `generate()` calls (D-007).
3. `src/generate.py`: the stop at the first newline fired on the opening
   ```` ```python ```` fence, so output was empty. It now stops at the first
   complete non-fence line.

**Results (one instance, falesiani/torch_ga, k = 5)**
- Stub: both pipelines run end to end; retrieval EM A = 0, B = 1.
- Real model: A generated `self._blade_indices = {...}` (ES 0.292); B
  generated `self._cayley_tensor = get_cayley_tensor(...)` (ES 0.787).
  Reference: `_list = get_cayley_tensor(self.metric, self._bases, self._blades)`.
  One instance is a smoke test, not a result.

**Checked, no change needed**
- The model drops the line's leading indentation, but `metrics._norm` strips
  leading and trailing whitespace, so EM and edit similarity are unaffected.

**Verification**
- `pytest tests`: 35 passed after each change.
- No unit test covers the new stop logic, because tests never load MLX. It
  is exercised only by `02_smoke_test.py --real`.

---

## 2026-10-11 (3): Dependency break fixed; per-step machine time

**Problem found.** Retrieval could not run. `jinaai/jina-embeddings-v2-base-code`
loads its own model code, which imports `find_pruneable_heads_and_indices`
and reads `config.is_decoder`; transformers 5.x removed both.
`requirements.txt` set only lower bounds, so a fresh install pulled
transformers 5.19.0. The e2e test and unit tests didn't catch it because
they don't load the real embedder. Monkeypatching the missing function only
moved the failure to the next missing attribute, so I abandoned that approach.

**Fix.** Upper bounds added to `requirements.txt`:
- `transformers>=4.44.0,<5`
- `sentence-transformers>=3.0.0,<5`
- `mlx-lm>=0.18.0,<0.30` (0.30+ requires transformers 5)

Verified first in a throwaway venv (embedder loads, embeds and ranks
sensibly; MLX loads Qwen and reports timing stats), then applied to `.venv`.
Result: transformers 4.57.6, sentence-transformers 4.1.0, mlx-lm 0.29.1;
`pip check` clean; 35 tests pass.

**Re-measured.** Throughput on mlx-lm 0.29.1 is about 4% slower (8.22 s vs 7.88 s
at 3k tokens). A 40-instance retrieval-only timing per pipeline gave about
2 s per instance and real prompt lengths. Both runs wrote to the job tmp dir,
not to `results/`.

**Files changed**
- `requirements.txt`: the three upper bounds above.
- `docs/DECISIONS.md`: D-003 update paragraph. The realistic generation-sweep
  estimate is about 30 h, replacing the 52 h upper bound.
- `docs/PLAN.md`: new §10, machine load and time per remaining step.

---

## 2026-10-11 (2): Throughput measured, D-003 filled

**Decisions**
- D-003 recorded in `DECISIONS.md`. Measured rates: ~386 tok/s prefill and
  ~38 tok/s generation at 3k tokens; prefill falls to 312 tok/s at 11k tokens.
  Upper-bound projection for the generation sweep (k = 1, 5, 20): ~52 h, below
  D-006's 60 h trigger, so the work stays local.

**Files changed**
- `src/generate.py`: `MLXGenerator` now stores `last_stats` (prompt_tps,
  generation_tps, token counts, peak memory), taken from mlx-lm's final
  streamed `GenerationResponse`. Observational only; generated output and the
  stop-at-newline logic are unchanged. Not a chunker file, so pipeline
  isolation is unaffected.
- `scripts/01_measure_throughput.py`: shows prefill and generation tok/s for
  each run, and the summary gives medians, generated tokens and peak memory.
  It falls back to the old upper-bound estimate when the backend reports
  no stats.
- `docs/DECISIONS.md`: D-003 filled in.
- `CLAUDE.md`: "Current state" updated for D-003.
- `NEXT.md`: now points to the retrieval-only runs.

**Runs (outputs in the job tmp dir, not in the repo)**
- `01_measure_throughput.py --n 20`, first run, which included downloading the
  ~8 GB model to the HuggingFace cache.
- `01_measure_throughput.py --n 3 --prompt-tokens {1000,6000,11000}`, to see how
  prefill speed scales with prompt length.
- Ad-hoc tokenisation of `cropped_code` over the 2,000-instance sample, giving
  the prefix-length distribution recorded in D-003. Throwaway script.

**Verification**
- `pytest tests`: 35 passed after the edits.

**Noticed, not changed**
- The script's printed projection uses every value in `retrieval.k_values` and
  a fixed prompt length. Generation actually runs only at `--k 1,5,20` (D-006)
  with prompts that grow with k. Read projections from D-003, not from the
  script output.
- Prompts are sent as raw text, without the tokenizer's chat template, to an
  Instruct model. This is consistent across both pipelines, so it isn't a
  confound, but it may lower absolute accuracy. Worth deciding before the
  freeze.

---

## 2026-10-11: D-002 settled, environment set up

**Decisions**
- D-002 recorded in `DECISIONS.md`: Option 1, reframed explicitly. Both
  pipelines chunk RepoBench's supplied candidate pool, and the thesis claims
  "re-chunking a supplied candidate pool", not repository-level chunking.
  Chosen by the author; Option 2 (cloning repositories) rejected for schedule
  reasons and recorded as future work.

**Evidence gathered**
- `scripts/00_inspect_dataset.py --n 10`: `context` is a list of
  `{identifier, path, snippet}` dicts, one per imported cross-file name.
- Ad-hoc shape check over the first 500 seeded instances (5,459 snippets) with
  Python's `ast.parse`: 87.3% one top-level def/class, 8.8% assignments only,
  3.5% unparseable, 0.4% empty; `gold_snippet_index` valid 500/500. The script
  was a throwaway and is not in the repo; the method is described in D-002.

**Files changed**
- `docs/DECISIONS.md` — D-002 filled in (decision, evidence, consequence,
  rejected alternative); stale "Rationale: fill in" placeholder removed.
- `src/data.py` — `context_snippets()` docstring now states the verified
  format instead of "inspect before relying on this". No behaviour change.
- `CLAUDE.md` — "Current state" updated: D-002 settled; note on the venv.
- `NEXT.md` — now points to the throughput measurement (D-003).
- `docs/CHANGELOG.md` — this file, created.

**Environment (not tracked by git)**
- Created `.venv` with Python 3.13 (`/opt/homebrew/opt/python@3.13`). The
  system default is 3.14; avoided in case dependency wheels lag behind it.
- `pip install -r requirements.txt` — all packages installed, including
  `mlx-lm`, `tree-sitter`, `chromadb`.
- `pip install pytest` — **not in `requirements.txt`**. Left unadded pending
  the author's say-so; a clean-clone reproduction will need it.

**Verification**
- `pytest tests` — 35 passed, including
  `test_pipeline_configs_share_the_same_token_budget`.
- `tests/e2e/run_e2e.py --n 60 --corpus large` — ran clean.

**Reverted**
- The e2e run rewrote six files in `validation/` (committed versions were from
  an `--n 30` run). Restored with `git checkout -- validation/`; nothing there
  is evidence.

**Not done**
- Nothing committed; the author commits.
- Throughput measurement (D-003) not run — next step in `NEXT.md`.
- Noticed, not changed: `01_measure_throughput.py` reports mean seconds and a
  prefill upper bound, but not generation tok/s separately, although D-003
  asks for it.
