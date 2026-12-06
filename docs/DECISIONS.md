# Decisions log

Every entry here becomes Methodology prose later. Write them properly the first
time: state the decision, the alternatives considered, and the reason. Fifteen
minutes at the end of each session.

Format: `D-NNN | date | decision | alternatives | rationale`

---

## D-001 | 2026-10-04 | Inference runtime: MLX on local Apple Silicon

**Decision.** Generation runs locally via `mlx-lm` on an Apple M4 Pro with 48 GB
unified memory, using the 8-bit conversion of Qwen2.5-Coder-7B-Instruct.

**Alternatives considered.** (a) vLLM with 4-bit AWQ on a rented 24 GB NVIDIA
GPU, as specified in the research proposal. (b) A hosted OpenAI-compatible
inference API serving the same open-weight model.

**Rationale.** vLLM does not support Apple Silicon GPUs and AWQ is a CUDA-specific
kernel format, so the proposal's stack cannot run on the available hardware. With
48 GB of unified memory the model fits at 8-bit (~8 GB) with substantial headroom,
which additionally removes aggressive 4-bit quantization as a confound — the
proposal only specified 4-bit AWQ in order to fit a 24 GB VRAM budget that does
not apply here. The study isolates the retrieval architecture and holds the
generator frozen, so the serving runtime is an implementation detail provided it
is documented and held identical across both pipelines, which it is.

---

## D-002 | 2026-10-11 | Chunking source: what the AST chunker actually parses

**Decision.** Option 1, reframed explicitly. Both pipelines chunk the candidate
pool that RepoBench supplies in `context`. The thesis claims to measure
*re-chunking a supplied cross-file candidate pool*, not repository-level
chunking, and the Methodology must say so.

**Evidence.** `scripts/00_inspect_dataset.py --n 10` on
`tianyang/repobench_python_v1.1`, split `cross_file_first`, seed 42:
- `context` is a list of `{identifier, path, snippet}` dicts, one per
  cross-file name the target file imports. Instance 1 (nttcom/WASB-SBDT,
  `src/losses/heatmap.py`) shows this directly: six items `BCELoss`, `WBCELoss`,
  `BinaryFocalLoss`, `DiceLoss`, `ComboLoss`, `QualityFocalLoss`, each the whole
  class body from its own file, and they match the six local imports in
  `import_statement` one for one.
- Over the first 500 instances of the same seeded sample (5,459 items, 10.9 per
  instance), each snippet was run through Python's `ast.parse`: 87.3% are exactly
  one top-level `def`/`class`, 8.8% are module-level assignments only, 3.5% do
  not parse, and 0.4% are empty. `gold_snippet_index` is in range for 500/500.
- Snippet sizes vary widely (0 to 142,804 chars; instance 6 contains a whole
  `transformers` modelling class), so token budgets, not snippet counts, govern
  how much context fits.

**Consequence.** The pool is already segmented by definition, so the AST chunker
mostly reproduces boundaries that already exist. Its expected advantage comes
from splitting oversized definitions and from the character splitter cutting
across definitions, not from finding structure in raw files. A small measured
effect is therefore a finding about this setting, not a defect, and it must not
be generalised to whole-repository indexing. The ~4% of unparseable or empty
snippets go through the AST chunker's existing fallback
(`src/chunkers/ast_chunker.py::_fallback`). No instances are excluded.

**Alternative rejected.** Option 2, cloning the repositories and indexing real
files, would support the stronger repository-level claim. It needs repository
resolution, version pinning to `created_at`, remapping of the gold snippet, and
exclusions for repositories that have moved. With the code freeze on 1 November
and about 18% schedule slack (PLAN.md §5), that is not affordable. It is recorded
as future work.

**The question.** RepoBench v1.1 instances carry a `context` field. If that field
is an already-retrieved pool of candidate cross-file snippets, then those snippets
are function- and class-shaped already and chunking them structurally measures
very little. If it is raw cross-file source text, both pipelines can chunk it
directly and the comparison is clean.

**Options.**
- **Option 1 — chunk the supplied context.** Cheap, fully reproducible from the
  HuggingFace dataset alone, no network dependency on GitHub. Risk: may understate
  the AST effect because the candidate pool is already structurally segmented.
- **Option 2 — clone source repositories and index real files.** Closest to the
  enterprise scenario the thesis argues about and the strongest answer to the
  research questions. Costs a repository-resolution step, and some repositories
  will have moved or been deleted since 2023.

---

## D-003 | 2026-10-11 | Measured local throughput

**Measurement.** `scripts/01_measure_throughput.py` on the M4 Pro (48 GB),
`mlx-community/Qwen2.5-Coder-7B-Instruct-8bit`, mlx-lm 0.32.0, greedy decoding,
stop at first newline. Rates are medians of mlx-lm's own per-call figures.

| Prompt tokens | Runs | Mean s/run | Prefill tok/s | Generation tok/s | Peak memory |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 3 | 2.71 | 388 | 46.3 | 8.7 GB |
| 3,000 | 20 | 7.88 | 386 | 38.3 | 8.9 GB |
| 6,000 | 3 | 17.91 | 340 | 32.9 | 9.1 GB |
| 11,000 | 3 | 35.18 | 312 | 34.3 | 9.4 GB |

Across the 20 runs at 3,000 tokens the spread was 7.67–8.08 s. Each run generated
5 tokens, because the synthetic prompt elicits a short line.

**Reading.** Run time is almost entirely prefill. Decoding 15 tokens at ~35
tok/s costs about 0.4 s, under 5% of a typical run. The cost of a run is
therefore set by prompt length, and prompt length is set by k. Prefill is about
13% slower per token at 11k tokens than at 3k. Memory is not a constraint.

**Prompt length in the real sample.** Every prompt carries the file prefix
(`cropped_code`) untruncated. Over the seeded 2,000-instance sample, the prefix
averages 768 tokens (p50 825, p99 1,801, max 2,716), so no prompt approaches
the model's context limit. RepoBench's `level` labels (2k–128k) describe the
candidate pool, not the prefix. Prompt length is therefore about 770 tokens of
prefix plus at most k × 500 tokens of retrieved chunks (`max_chunk_tokens`).

**Projection for the generation sweep** (D-006: k = 1, 5, 20, 2,000 instances,
2 pipelines), assuming every retrieved chunk is a full 500 tokens:

| k | Prompt ≤ tokens | s/run |
|---:|---:|---:|
| 1 | ~1,300 | ~3.5 |
| 5 | ~3,300 | ~8.6 |
| 20 | ~10,800 | ~35 |

That is about 47 s per instance per pipeline, or about **52 hours** in total.
This is an upper bound. Chunks are often under 500 tokens, and pools average
10.9 snippets, so k = 20 frequently returns the whole pool. The exact figure
comes from the `prompt_tokens` column of the retrieval-only run.

The script's own printed projection (43.8 h) is not the one to use. It assumes
all five k values and a fixed 3,000-token prompt, so it gets both the run count
and the prompt length wrong.

**Consequence.** The upper bound is below the 60-hour trigger in D-006, so the
contingency backend is not invoked and generation stays local. It is higher
than D-006's 20–25 h estimate, which assumed shorter prompts. If the
retrieval-only run shows mean k = 20 prompts near 10k tokens, the 60-hour margin
is thin, and dropping k = 20 from the generation sweep is the cheapest lever.
It removes about three quarters of the time.

**Update (same day): measured prompt lengths, pinned stack.** The embedder
would not load under transformers 5.x (see CHANGELOG), so the stack is now
pinned to transformers 4.57.6, sentence-transformers 4.1.0 and mlx-lm 0.29.1.
Re-measured at 3,000 tokens on that stack: 8.22 s/run, 376 tok/s prefill, 37.5
tok/s generation. That is about 4% slower than the figures above, which were
taken on mlx-lm 0.32.

A retrieval-only run over the first 40 seeded instances gave real mean
`prompt_tokens`:

| | k = 1 | k = 5 | k = 20 (max) |
|---|---:|---:|---:|
| Pipeline A | 1,204 | 2,487 | 6,261 (10,833) |
| Pipeline B | 1,057 | 1,980 | 4,628 (8,021) |

Applying the measured prefill rates gives about 29.5 s per instance for A and
22.3 s for B across k = 1, 5, 20. That is roughly **30 hours** for the full
generation sweep, and about 25–35 h given that the sample is only 40 instances.
This replaces the 52 h upper bound and is well inside the 60 h trigger.
Retrieval-only measured 2.0–2.1 s per instance per pipeline, so about 2.3 h for
both pipelines at 2,000 instances.

**Update (2026-10-12): full-sample prompt lengths.** On all 1,999 instances,
mean `prompt_tokens` at k = 1/5/20 is A 1,168 / 2,466 / 6,158 and B 1,078 /
1,984 / 4,494 (max A 11,815, B 11,221). These are within ~3% of the
40-instance sample above, so the ~30 h projection is unchanged.

**Update (2026-10-13): projection for budget generation (D-011).** Mean
`prompt_tokens` at T = 1,000/2,000/4,000 is A 1,625 / 2,390 / 3,813 and
B 1,621 / 2,424 / 3,849. At 376 tok/s prefill, plus ~0.6 s decode per run and
~1.7 s retrieval per instance, that is about 24.4 s per instance and
**~13.5 h per pipeline, ~27 h for both** (range ~23–32 h). It is slightly below
the k = 1, 5, 20 projection: the budgets cap A's long k = 20 prompts, and B now
pays the same as A per instance, by design. Machine use during the run slowed
retrieval by up to 4× (CHANGELOG 2026-10-12 (7)), so the range assumes an idle
machine.

**Update (2026-10-13): measured on the 50-instance pilot.** End-to-end,
including retrieval and model load, B ran at 28.1 s per instance (23 min 23 s
for 50). Per-record generation means at T = 1,000/2,000/4,000: A 5.5 / 7.8 /
12.1 s, B 5.7 / 8.1 / 12.5 s. This is slower than the 24.4 s projection, which
under-counted decode on long lines and the per-instance retrieval overhead.
**Revised: ~15.5 h per pipeline, ~31 h total (range ~28–35 h), idle machine.**

B's prompts are shorter than A's at every k. That is the token-footprint effect
the thesis measures, observed here only as a side effect of timing. It is not
a result.

---

## D-004 | 2026-10-04 | Syntactic validity adopted as a reported metric

**Decision.** `src/chunkstats.py::syntactic_validity` measures the proportion of
chunks that parse as standalone Python (after dedenting). It is reported in the
Results chapter alongside EM, ES and TER.

**Rationale.** The proposal asserts that AST chunking "maintains syntactic
integrity". Asserting it is weaker than measuring it, and the measurement is
nearly free. A harness dry run on synthetic files larger than the chunk budget
gave 66.7% for character chunking against 100% for AST chunking, which suggests
the metric discriminates sharply. Confirm on real RepoBench data.

---

## D-005 | 2026-10-04 | Comparison is reported at matched token budget, not matched k

**Decision.** The headline comparison plots accuracy against mean context tokens
across the k-sweep. Matched-k figures are reported only as a secondary table.

**Rationale.** In the dry run Pipeline B appeared significantly *worse* at k=1
(ES difference -0.33, p<0.001) purely because its smaller chunks meant it
retrieved 36 tokens against the baseline's 166. At matched token budget the same
data showed B reaching full retrieval accuracy on 522 tokens where A needed 780.
A matched-k headline would have reported the opposite of the truth, so the
budget-matched curve is the primary analysis and this is stated explicitly in
the Methodology chapter.

---

## D-006 | 2026-10-10 | Compute: stay local, with two efficiency changes

**Decision.** The full sweep runs on the M4 Pro as planned. No cloud GPU, no
hosted API. Two changes reduce the machine time rather than moving the work.

**Change 1 — retrieval and generation are separate runs.** Retrieval exact match
and token footprint, which answer RQ1 and RQ2, require no LLM: chunking,
embedding and search are sufficient. `--retrieval-only` therefore covers the
**full** five-point k-sweep in minutes. Generation runs separately for RQ3 on a
narrower sweep (`--k 1,5,20`). The two modes write to separate result files so
resume stays correct.

**Change 2 — decode stops at the first newline.** The task produces one line,
roughly fifteen tokens. Decoding the full 64-token budget and discarding the
remainder was costing about three times the necessary decode. `MLXGenerator`
now streams and breaks at the first newline after real text.

Together these take the projected sweep from roughly 44 hours to roughly 20-25,
subject to the D-003 measurement.

**Alternatives considered.** (a) Rent a cloud GPU — RunPod RTX 4090 at about
$0.34/GPU-hour, roughly 3-4 hours of compute for a few dollars. (b) A hosted
OpenAI-compatible API — Fireworks serves this exact model at about $0.20 per
million tokens, roughly $10-15 for the sweep. (c) Google Colab Pro at $9.99/month
or Pro+ at $49.99/month.

**Rationale.** The binding constraint on this project is the researcher's hours,
not machine hours: of roughly 125 hours of remaining work, about 90 are writing,
and the benchmark runs unattended overnight. Every cloud option spends scarce
human hours on setup and a methodology rewrite in order to save machine hours
that are already free and asynchronous. Colab is the strongest of the three
because the proposal already names it, but true background execution requires
Pro+ at five times the price, and no tier guarantees which GPU is allocated,
which would make the run a heterogeneous compute environment that then has to be
documented. Staying local also keeps a clean reproducibility claim and supports
the thesis argument directly: the entire evaluation ran on a single consumer
laptop at zero marginal cost.

**Contingency, with an explicit trigger.** `OpenAICompatGenerator` is implemented
and configured against Fireworks but unused. If `01_measure_throughput.py`
projects more than **60 hours** for the generation sweep, switch to it (about
$15) or reduce `dataset.sample_size` to 1,000. Switching supersedes D-001 and
must be recorded here with the provider, the exact model string and the date,
together with a note in the Methodology that determinism becomes best-effort
because the serving stack is outside our control.

---

## D-007 | 2026-10-11 | Prompt format: chat template for the Instruct model

**Decision.** `MLXGenerator` wraps the prompt as a single user turn using the
tokenizer's own chat template (`apply_chat_template`,
`add_generation_prompt=True`) before generation. The prompt text
(`PROMPT_TEMPLATE`) is unchanged. The wrapping is identical for both pipelines.

**Evidence.** In the first real smoke test, run on instance 0
(falesiani/torch_ga), the raw untemplated prompt made
Qwen2.5-Coder-7B-*Instruct* emit chat control tokens instead of code
(`'<|im_start|> ```<|im_end|>'`) in both pipelines, scoring 0.12 edit
similarity. Every generation metric in the sweep would have measured prompt
formatting, not retrieval. With the template applied, the model returned real
code. Pipeline A gave `self._blade_indices = {...}` (ES 0.29). Pipeline B, whose
retrieval hit the gold snippet, gave
`self._cayley_tensor = get_cayley_tensor(self._metric, self._bases, self._blades)`
(ES 0.79).

**Consequential fix.** Under the template the model usually opens with a
markdown fence line (```` ```python ````) even though the prompt forbids fences.
The stop-at-newline logic from D-006 counted the fence as the first line and
returned an empty string. It now stops only once a complete non-fence line
exists. `_first_code_line` already discarded fences in post-processing.

**Alternatives considered.** (a) Switch to the base model
(Qwen2.5-Coder-7B, not Instruct), which completes raw text natively. That
would supersede D-001's model choice and require a fresh throughput
measurement. (b) Keep raw prompts and post-filter the control tokens. That
does not work, because no code is produced to recover.

**Rationale.** The Instruct model is trained only on templated input, and the
`openai` contingency backend already sends the prompt as a chat message, so
templating makes the two backends consistent. Prompt format is a held-constant
variable for the Methodology's controlled-variables table.

**Effect on D-003.** The template adds about 30 prompt tokens per call, and the
fence line adds about 3 generated tokens before the code. Together that is
roughly +0.5 s per run, or about +1.7 h on the ~30 h generation projection.
`prompt_tokens` in the results is counted on the untemplated prompt; the
template overhead is constant and identical for both pipelines.

---

## D-008 | 2026-10-11 | AST chunker: oversized definitions keep their header

**Decision.** When a node is over `max_chunk_tokens` and has a block body, the
AST chunker now keeps its header verbatim and descends only into the body. The
header is decorators plus `def f(...):` / `class X(Base):`, or `if cond:` /
`for x in y:`. The header is joined to the first unit of the body when the two
fit the budget together, and otherwise becomes its own `<type>:header` chunk.
Breadcrumbs name decorated definitions by their function or class name.
Implemented in `ASTChunker._descend`.

**Why this was a bug, not a tuning choice.** The chunker's own comment and the
Methodology design promised to keep the header line when a definition is
split. The code instead walked every named child. tree-sitter models
`def`/`class` as anonymous tokens, so those keywords landed in no chunk, and
the name, parameter list and superclasses became separate fragments.

**Evidence.** From the manual chunk review (`docs/review/ast_chunks_sample.md`)
and statistics over the first 200 seeded instances (all chunks):

| | Before | After |
|---|---:|---:|
| Chunks | 11,218 | 10,916 |
| Bare header fragments (lone name / parameter list / superclasses) | 258 | 0 |
| `merged` chunks starting with a header fragment | 1,039 | 16 |
| Chunks under 20 tokens | 667 | 440 |
| Non-whitespace source characters in no chunk | 22,724 | 13,456 |

37.7% of snippets exceed 500 tokens and are split, and they produce 88% of
Pipeline B's chunks, so the bug affected most of B's index.

**Why it went undetected.** The e2e harness and the dry run substitute a fake
tree-sitter built on Python's `ast` (`tests/e2e/fakes.py`). In the fake, a
`def` node's children are its body statements, with no name, parameter or
block nodes, so the bug could not appear there. The new tests in
`tests/test_chunkers.py` run the real parser in a subprocess, because
`tests/test_generate.py` installs the fakes for the whole pytest session. They
fail on the old chunker (4 of 5) and pass on the new one.

**Scope.** Only `src/chunkers/ast_chunker.py` changes behaviour; Pipeline A is
untouched. A pilot retrieval run of Pipeline A on the unchanged code is kept
in `results/pilot/`. Pipeline B was never run on the old chunker.

**Known residuals, not fixed.**
- Oversized nodes *without* a block body (large assignments, dict or call
  literals) still use the plain walk and drop anonymous tokens (`=`, commas,
  brackets). This accounts for most of the 13,456 characters above.
- Line 1 of a nested node is flush-left while the rest keeps its indentation.
- Some chunks exceed the budget slightly. Merging and splitting measure raw
  text, but `n_tokens` includes the breadcrumb, and a single line longer than
  the budget cannot be split. Context and prompt tokens are measured on the
  rendered text for both pipelines, so the headline token axis stays honest.

---

## D-009 | 2026-10-11 | Retrieval: add gold line coverage alongside EM

**Decision.** Every retrieval record now also stores `gold_coverage`: the share
of the gold snippet's non-blank lines found in the retrieved chunks that were
cut from the gold snippet itself. Lines are compared with whitespace stripped,
as a multiset. `04_analyze.py` reports mean coverage and `gold_full`
(coverage = 1) per pipeline and k. It also runs paired bootstrap tests on
coverage and McNemar on `gold_full`. Retrieval EM is kept unchanged for
continuity with the proposal.

**Why.** Retrieval EM scores 1 only if the whole gold snippet appears
contiguously in the retrieved text. 740 of the 2,000 sampled gold snippets
(37.0%) are over 500 tokens, so both chunkers must split them, and breadcrumb
lines then sit between the pieces. EM is therefore structurally 0 for those
instances in both pipelines. That caps EM at about 63% and silently restricts
RQ1 to small definitions, which are the cases where chunking strategy matters
least.

**Design choices.**
- *Only chunks from the gold snippet count.* Chunks carry the snippet they
  were cut from in `file_path` (`runner.snippet_path(i)`), so a common line such
  as `return self` cannot be credited from an unrelated definition.
- *Multiset, not set.* A line counts at most as often as it occurs in the
  gold, so Pipeline A's 50-token chunk overlap cannot inflate coverage.
- *Lines, not byte spans.* The two chunkers record offsets in different units
  (A in characters via `str.find`, B in UTF-8 bytes), so span arithmetic would
  break on non-ASCII source. Line matching needs no offsets. It slightly
  disadvantages a chunk boundary that falls mid-line, which only Pipeline A can
  produce, and only when a single line exceeds the budget.

**Consequence.** Retrieval-only runs for both pipelines are re-run (pilot A
file moved to `results/pilot/`). The headline analysis stays accuracy against
mean context tokens (D-005); coverage is a second accuracy axis, not a
replacement.

---

## D-010 | 2026-10-12 | AST chunker: enforce the token budget exactly

**Decision.** Two fixes to `src/chunkers/ast_chunker.py`, so that no Pipeline B
chunk exceeds `max_chunk_tokens` of raw text. That is the same contract
Pipeline A's splitter already met.
1. `_split_long_line()`: a single line over the budget is cut by token count.
   Previously `_split_lines` could cut only at newlines.
2. `_merge_small()` measures the actual joined text when deciding whether the
   next unit fits. Previously it summed the parts' token counts and ignored the
   joining newlines.

**Evidence.** The first full retrieval run with D-008/D-009 (2026-10-11) showed
a k = 20 prompt of 70,037 tokens. One context snippet in tobagin/whakarere
embeds a PNG as base64 on a single 93,000-character line, which became one
69,016-token chunk. That is more than twice the model's 32k context, and it
would have failed or been truncated in the generation sweep. Comparing the
two chunkers on the first 200 seeded instances then exposed the merge
overshoot:

| | Pipeline A | B before D-010 | B after D-010 |
|---|---:|---:|---:|
| Chunks with raw text > 500 tokens | 0 | 76 | **0** |
| Max raw-text tokens | 499 | 548 (69,016 on the blob instance) | **500** |
| Chunks with rendered text (incl. breadcrumb) > 500 | 53 | 312 | 290 |
| Max rendered tokens | 505 | 560 | 518 |

**The breadcrumb remainder is left as is, on purpose.** Both pipelines apply
the budget to raw text and add the breadcrumb afterwards. B's breadcrumbs are
longer (11.1 vs 6.3 tokens on average), because they name the enclosing class
or function. The policy is symmetric, and every token-footprint figure
(`context_tokens`, `prompt_tokens`) is measured on the rendered text, so the
headline axis (D-005) already charges B for its longer breadcrumbs.

**Why the old tests missed it.** `test_merge_respects_max_budget` uses a
word-counting stand-in tokenizer, for which a joining newline costs nothing.
New tests: `test_merge_counts_the_joining_newlines`, using a character counter,
and `test_single_line_over_budget_is_cut_by_tokens`.

**Consequence.** Pipeline B's retrieval run of 2026-10-11 is superseded and moved
to `results/pilot/2026-10-11_pre-D010/` with its summary and figure. B was
re-run on 2026-10-12. Pipeline A is unaffected: neither its chunker nor the
runner changed.

---

## D-011 | 2026-10-12 | Primary comparison: retrieval to a fixed token budget

**Decision.** The headline A-vs-B comparison is run at a **matched token budget**,
not inferred from the k-sweep. For each budget T, chunks are taken in rank
order until the next chunk would push the total rendered context tokens over
T (`src/index.py::select_within_budget`). Both pipelines therefore get the same
T on every instance, and the paired bootstrap and McNemar tests compare like
with like. The k-sweep stays as the secondary, matched-k table (D-005).

- **Budgets:** retrieval-only at T = 500, 1,000, 2,000, 3,000, 4,000
  (`retrieval.budgets` in `configs/base.yaml`). Generation at T = 1,000,
  2,000, 4,000, **replacing** generation at k = 1, 5, 20.
- **Last-chunk rule: stop, don't truncate.** The sweep stops at the first
  chunk that does not fit. No chunk is cut and none is skipped, so the context
  is always a prefix of the ranking. The budget bounds the context
  (context_tokens ≤ T); it is not filled exactly.
- **Output:** `results/pipeline_{a,b}.budget[.retrieval].jsonl`, keys
  `<instance>|<pipeline>|t<T>`, with `budget` and `n_retrieved` in place of `k`.
  `04_analyze.py` prints this sweep first, as PRIMARY, and writes
  `results/summary_budget.csv`.

**Options considered** (laid out to the author 2026-10-12):
1. Retrieval to a fixed budget (chosen).
2. Analysis only, on the existing k-sweep: pairing nearby k values,
   area under the per-instance accuracy-vs-tokens curve, or a logistic
   mixed model with log tokens as a covariate. Rejected as primary: the
   matches are approximate or depend on an assumed model, and generation would
   have only three points per pipeline, at different token levels.
3. Both, with generation at k and at budgets. Rejected: about 60 h of
   generation, at the descope trigger.

**Rationale.** D-005 makes accuracy vs context tokens the headline, but the
matched-k paired tests answered a different question. A k-sweep compares A
and B at different token levels: B uses 25–30% fewer tokens per k. Matching the
budget at retrieval time is the only design that gives a paired test at equal
cost per instance, for retrieval and generation alike.

**Defaults chosen by Claude, open to the author.** The author approved Option 1
("go ahead with option 1 as your recommendation") without choosing the
last-chunk rule or the budgets. Stop was chosen over truncate because
truncation would put a cut chunk in nearly every prompt, which is the defect
the AST chunker exists to avoid. Generation budgets 1,000/2,000/4,000 roughly
span A's k = 3 to k = 15 and keep the sweep near the ~30 h projection (D-003).

**Confirmed by the author (2026-10-13):** stop rule, and generation at
T = 1,000 / 2,000 / 4,000.

**Known effect, to disclose in Methodology.** Under the stop rule, a pipeline
with larger chunks leaves more of the budget unused. That comes from the
chunker, so it is part of the effect being measured, not noise. It is reported
as `fill` (context_tokens / T) and `empty` (share of prompts where even the
top-ranked chunk does not fit). At T = 500, rendered chunks of up to 500 raw
tokens plus a breadcrumb may not fit at all, so `empty` matters most there.

**Isolation.** The rule runs downstream of the chunker, is configured in
`base.yaml`, and does not branch on pipeline. CLAUDE.md's one-component rule
holds.

---

## D-012 | 2026-10-13 | Holm correction across budgets

**Decision.** Paired tests in the matched-budget sweep (D-011) are corrected for
multiple comparisons with Holm–Bonferroni. Each metric is one family tested
across its budgets: retrieval EM (McNemar), gold coverage (bootstrap),
generation ES (bootstrap) and generation EM (McNemar). `04_analyze.py` prints
the raw p and `p_holm`; `p_holm` is the inferential figure. Chosen by the author.

**Rationale.** The thesis claim is "B is better at matched budget". Testing
that at five budgets without correction gives roughly five chances at a false
positive. Holm controls the family-wise error rate, is uniformly more powerful
than Bonferroni, and needs no independence assumption. That matters here,
because budgets on the same instances are strongly correlated.

**Effect on current results (retrieval, 2026-10-12).** EM: no budget has
p_holm < 0.05 (smallest 0.084 at T = 4,000). Gold coverage: only T = 3,000
(p_holm 0.040); T = 1,000–4,000 otherwise sit at 0.06–0.07. Retrieval
differences at matched budget are therefore at most marginal.

**Not corrected:** the secondary matched-k tables, which are descriptive
(D-005); and families across metrics. Each metric answers a different research
question.

---

## D-013 | 2026-10-13 | Generation stops at the chat end-of-turn token

**Decision.** `MLXGenerator` treats `<|im_end|>` and `<|endoftext|>` as
end-of-output. Streaming stops when either appears, and `_first_code_line`
cuts the text at the first marker, for every backend.

**Evidence.** The first generation pilot (2026-10-13) produced
`...text_encoder)<|im_end|>` and one other leaked marker in 19 completions. The
MLX model's `config.json` sets `eos_token_id` 151643 (`<|endoftext|>`), while
the tokenizer's chat EOS is `<|im_end|>` (151645). So mlx-lm decoded the chat
end-of-turn as text instead of stopping. The leaked records took 9.6 s and
14.6 s, but the re-run after the fix took about the same (9.9 s and 14.8 s).
Their time is prefill on long prompts (about 3,000 and 5,200 tokens), not
extra decoding, so the leak cost almost no time.

**Rationale.** It is a bug fix, applied identically to both pipelines. It
changes scoring only where a marker leaked, and there the marker was always
wrong to keep. The stopped pilot is kept in `results/pilot/2026-10-13_pre-D013/`.

---

## D-014 | 2026-10-14 | Prompt and breadcrumbs follow RepoBench's format

**Decision.** Three changes, applied identically to both pipelines:
1. Breadcrumbs carry each snippet's real repository path (`context[i].path`,
   e.g. `src/losses/bce.py`) instead of a placeholder `context_{i}.py`. This
   resolves review finding F4. The placeholder is kept only for rows with no path.
2. The "Current file" section of the prompt starts with `# Path: <file_path>`
   and the file's `import_statement`, then `cropped_code`
   (`src/generate.py::current_file`).
3. Gold matching (`gold_coverage`) uses the snippet index the runner stores in
   `Chunk.meta["snippet_index"]`, not the path, because several snippets can
   share one path.

The retrieval query is unchanged: the last 30 lines of `cropped_code`.

**Evidence.** Pre-generation audit A1 (`docs/review/pre_generation_audit_2026-10-14.md`).
A scratch run on the 50 pilot instances at T = 2,000 raised ES from 0.354 to
0.454 (A) and from 0.371 to 0.433 (B), and EM from 0.10 to 0.14 / 0.12. Prompts
grew by about 225 tokens (+9%). On a real-model check, instance 1
(`self._loss = BCELoss()`) went from a miss to an exact match.

**Rationale.** The proposal's schema (Table 7.1) includes `import_statement`,
and its preprocessing (§7.2) resolves import paths "to aid the retriever". D-002
found that the `context` items correspond one for one to the file's imports.
Omitting the imports withheld the information that ties the retrieved
definitions to the file, and made the prompt unlike RepoBench's own. The change
is not neutral between the pipelines: in the scratch run A gained more than B.
So it had to be made before the generation run, never after.

**Not adopted:** resolving relative imports to absolute paths (§7.2). 613 of the
2,000 instances have relative imports; they are passed through as RepoBench
supplies them. Rewriting imports would alter the benchmark's input, and the real
snippet paths already make the mapping available to the model.

**Consequence.** All retrieval files and the 50-instance generation pilot were
superseded. They are in `results/pilot/2026-10-14_pre-D014/`. Retrieval was
re-run on 2026-10-14. Generation projection: ~33 h (D-003 basis + 7%).

---

## D-015 | 2026-10-14 | Run provenance: raw output, per-instance fields, pinned versions

**Decision.**
- Generation records store `raw` (decoded text before `_first_code_line`) and
  `gen_tokens`. Any later post-processing fix can then be recomputed from
  `results/` instead of re-running generation.
- Every record stores `level`, `created_at`, `gold_snippet_index` and
  `n_snippets`, for by-difficulty and contamination analyses.
- `scripts/03_run_benchmark.py` runs offline by default (`HF_HUB_OFFLINE=1`,
  `HF_DATASETS_OFFLINE=1`; `--online` overrides), so no Hub update can change a
  model, tokenizer, jina's remote code or the dataset mid-run.
- Each run appends a provenance line to `results/manifest.jsonl`
  (`src/manifest.py`): package versions, git commit and dirty-file count, and
  the snapshot hash each model and the dataset resolved to, plus the merged
  config.
- `requirements.lock.txt`: exact `pip freeze` of the environment that produced
  the results. `requirements.txt` keeps floors for development.

**Snapshots in use (2026-10-14):** Qwen/Qwen2.5-Coder-7B-Instruct (tokenizer)
`c03e6d35`; mlx-community/Qwen2.5-Coder-7B-Instruct-8bit `b292f3cb`;
jinaai/jina-embeddings-v2-base-code `516f4baf`; jinaai/jina-bert-v2-qk-post-norm
(remote code) `3baf9e3a`; tianyang/repobench_python_v1.1 `8a7cf0c8`. Python
3.13.15, mlx 0.32.3, mlx-lm 0.29.1, transformers 4.57.6,
sentence-transformers 4.1.0, torch 2.14.1, tree-sitter 0.26.0 /
tree-sitter-python 0.25.0, langchain-text-splitters 1.1.3. The HF and MLX
tokenizers encode identically (0 differences over 1,073 texts), so token counts
and the model agree.

**Rationale.** Audit A2–A4. A ~33 h run cannot depend on things that can
change silently, and the thesis must be able to name the exact weights and data.

---

## D-016 | 2026-10-14 | Departures from the research proposal

Recorded together so the Methodology can justify each one. Earlier entries
already cover vLLM/AWQ → MLX 8-bit (D-001) and Top-K → token budget (D-005,
D-011).

| Proposal (section) | Implemented | Reason |
|---|---|---|
| ChromaDB, one collection per pipeline (§7.3 Steps 1–3) | Exact in-memory cosine search (`InMemoryIndex`); `ChromaIndex` kept as a variant | Each instance has its own pool of ~11 snippets (D-002), so a persistent ANN store adds setup cost and approximation for no gain. Exact search is deterministic, which the reproducibility claim needs. §8.2 allows "a local vector database, such as FAISS or ChromaDB". |
| LangChain as orchestration (§7.3, §8.2) | LangChain's `RecursiveCharacterTextSplitter` only; the loop is plain Python | The splitter is the part the baseline's definition depends on. A framework around a single loop adds dependencies and hides the control flow the isolation argument relies on. |
| Preprocessing: collapse blank lines, resolve relative imports, drop binaries (§7.2) | Not applied | The corpus is RepoBench's pre-extracted snippet pool (D-002), not raw repositories: there are no binary files to drop, and changing the snippets would alter the benchmark input. Relative imports: see D-014. The one embedded-binary case (a base64 PNG) is handled by the budget rule (D-010). |
| Skip malformed files (§9.3) | Line-split fallback that keeps the content | Skipping would shrink B's index relative to A's and confound the comparison. Counts are reported (D-017). |
| Docker environment (§9.1) | `.venv` on Python 3.13 + `requirements.lock.txt` | Single machine, single user; the lock file and manifest give the reproducibility Docker was meant to provide (D-015). |
| Top-P 1.0, temperature 0 (§7.3 Step 4) | Greedy sampler (`temp=0`) | Equivalent: greedy decoding ignores top-p. |
| Top-K semantic search (§7.3 Step 5) | Token-budget selection (primary) + k-sweep (secondary) | D-005, D-011. |
| Contamination risk rated "Low" (§9.3) | Re-rated: plausible | RepoBench v1.1 instances are dated late 2023 (`created_at`); Qwen2.5-Coder was released in late 2024 and its training data may include them. The comparison stays valid, since both pipelines use the same model, but absolute accuracy may be inflated. Report as a limitation; `created_at` is now stored per record (D-015). |

---

## D-017 | 2026-10-14 | Analysis and reporting corrections

**Decision.** None of these changes a result file; all are recomputed from `results/`.
1. **Parse failures.** The single counter (88) was counting empty snippets.
   `ASTChunker` now counts `parse_failures` (tree-sitter raised),
   `empty_sources` and `error_trees` (parsed with ERROR nodes) separately.
   On the full sample: 22,128 snippets, 88 empty, 12 error trees, 0 failures.
   Chunk output is unchanged.
2. **Syntactic validity.** A chunk's first line loses its source indentation,
   so intact code failed with "unexpected indent". `chunkstats` now restores
   line 1's indentation before parsing. Applied to both pipelines.
3. **Edit similarity.** The thesis metric is the proposal's Eq. 2 (Levenshtein /
   max length); the docstring wrongly said "as used by RepoBench". RepoBench's
   own indel-ratio form is added as `es_repobench`, secondary, for comparison
   with published numbers.
4. **Budget analysis** (`04_analyze.py`) adds:
   - TER and accuracy per 1k tokens (proposal Eq. 3, RQ2);
   - `saturated`, the share of instances whose whole pool fits, plus the same
     paired tests on unsaturated instances only. At T = 4,000, 34% saturated in
     the superseded run, and those instances cannot differ in content;
   - **RQ3, reduced budget:** B at T paired against A at 2T on the same
     instances, with Holm across pairs. Whether B "maintains" A's accuracy needs
     a non-inferiority margin; **the author sets it** before reading the
     generation results.
   - **RQ3 margin, set by the author 2026-10-14, before any D-014 generation
     result existed:** edit similarity (Eq. 2), margin **0.02** absolute.
     B@T is non-inferior to A@2T when the one-sided paired-bootstrap test of
     H0: mean(B@T - A@2T) <= -0.02 rejects at alpha = 0.025, Holm-adjusted
     across the two pairs (B@1000 vs A@2000, B@2000 vs A@4000). Equivalently,
     the lower 95% bound lies above -0.02.
     *Why 0.02:* about 5% of A's ES (~0.35-0.45), a difference small enough
     to be practically negligible. The reason does not come from data.
     *Precision check (planning only, not the reason):* in the superseded
     50-instance pilot the per-instance ES differences had SD 0.14-0.18, so at
     n = 1,999 the 95% interval is about +/-0.008; the margin is testable. The
     author saw that pilot (B@T - A@2T about -0.025 there, n = 50) before
     setting the margin; the Methodology should say so.
     *Generation EM* has no margin: at ~0.10-0.14 it is too coarse. It is
     reported with its CI as supporting evidence only.
     Implemented: `src/stats.py::noninferiority`, `NI_MARGIN_ES` in
     `scripts/04_analyze.py`.
5. A bootstrap p of 0 is printed as `<1/n_resamples`, and every test uses
   5,000 resamples.

## D-018 | 2026-10-17 | Within-pipeline control for RQ3

**Decision:** alongside the RQ3 test (B@T vs A@2T, D-017), report the same
non-inferiority test within each pipeline: A@T vs A@2T and B@T vs B@2T. Same
metric (ES, Eq. 2), margin 0.02, one-sided alpha 0.025, Holm across the two
pairs within each pipeline.

**Why:** the RQ3 comparison changes two things at once, the pipeline and the
budget. A pass can mean B uses context more efficiently, or only that accuracy
stops improving past some budget whichever pipeline is used. The control
separates the two: if A also keeps its own accuracy at half the budget, a
B@T vs A@2T pass says nothing specific about B.

**Timing, to disclose:** added on 2026-10-17, after the generation results
were read (CHANGELOG 20). It is a secondary, interpretive analysis. It does not
change the pre-set RQ3 test, margin or decision rule.

**Result at the time of adding:** A@2000 vs A@4000 passes (diff -0.003), so the
B@2000 vs A@4000 pass reflects ES flattening above 2,000 tokens. At
1000 vs 2000, B passes against itself (diff -0.010) and A does not (diff
-0.018). The two halving costs were not compared directly (no
difference-in-differences test).

**Implemented:** `_noninferiority(..., title=)` in `scripts/04_analyze.py`.

---

## D-019 | 2026-10-27 | The index backend is named honestly in the configuration

**Decision.** `configs/base.yaml` now sets `index.backend: memory`, and the value
is honoured by a new factory, `src/index.py::build_index`, which `src/runner.py`
and `scripts/02_smoke_test.py` call instead of constructing `InMemoryIndex`
directly.

**Why.** The configuration previously declared `backend: chroma` while every run
used the in-memory exact-cosine index, because the runner ignored the key. The
discrepancy was recorded as "noticed, not changed" (CHANGELOG 25) and flagged in
two places in `ONBOARDING.md`. It became a defect worth fixing once the
Methodology chapter began describing the retrieval configuration: a thesis that
states exact cosine search while the committed configuration names a vector
database invites exactly the kind of challenge that is expensive to answer in a
viva.

**Behaviour is unchanged.** `memory` returns `InMemoryIndex`, which is what every
reported run already used, so no result in `results/` is affected and no re-run
is required. `ChromaIndex` is retained and reachable by setting the key to
`chroma`; it has no reported caller and belongs to the repository-scale variant
that D-002 rejected. An unknown backend now raises rather than failing silently.

**Verification.** The factory returns `InMemoryIndex` under the committed
configuration and rejects an unknown value; the end-to-end harness run
(`tests/e2e/run_e2e.py --n 20 --corpus large`) passes through the real runner,
including the resume check and the budget sweep; 32 unit tests pass in the
sandbox, with three modules skipped there only because `pytest` is not
importable in that environment. Run `pytest tests/ -q` in the project venv to
confirm the full suite.

**Scope note.** This is a configuration-honesty fix made after the code freeze
for results. It changes no computation. It is recorded here because the
Methodology chapter cites the configuration as evidence of what was held
constant, and that evidence must be accurate.

---

## D-020 | 2026-10-31 | No difference-in-differences test; the interval is reported descriptively

**Decision.** The two within-pipeline halving costs recorded in D-018 are *not*
compared by a formal hypothesis test. Chapter 5 reports the difference and its
bootstrap interval as a post-hoc, exploratory observation, explicitly labelled
as outside the pre-registered design, and draws no significance conclusion from
it. The pre-registered per-pipeline non-inferiority results stand as the
section's claim.

**The quantity.** Edit similarity (Eq. 2), halving from T = 2000 to T = 1000,
paired over the same 1,999 instances:

| | |
|---|---:|
| Halving cost, Pipeline B | -0.0096 |
| Halving cost, Pipeline A | -0.0177 |
| Difference in differences | **+0.0081** |
| SD of the per-instance difference | 0.2119 |
| Standard error | 0.0047 |
| 95% interval (normal approximation) | **[-0.0012, +0.0174]** |
| z | 1.71 |

**Why no test.** Three reasons, in order of weight.

1. *It cannot resolve the question.* The interval contains zero. A paired
   bootstrap would return p of roughly 0.09 and change no claim. The design
   resolves effects of about 0.009 ES and the observed effect is 0.008, so it
   sits just below the resolution of this experiment. Reaching significance at
   this effect size would need about 2,630 paired instances, 31% more than were
   sampled.
2. *It would be post-hoc.* The non-inferiority margin of 0.02 ES was fixed in
   D-017 on 2026-10-14, before any D-014 generation result existed, and that
   pre-registration is the strongest methodological property of the analysis.
   Introducing an unregistered test after seeing the results weakens it, and a
   post-hoc test that returns a null result reads as a failed search rather than
   as evidence.
3. *The claim does not need it.* The finding Chapter 5 asserts is
   per-pipeline: B at T = 1000 is non-inferior to B at T = 2000 (-0.010),
   while the same test does not establish non-inferiority for A (-0.018). Each
   is a pre-registered result in its own right.

**No result was peeked at to make this decision.** The point estimate of 0.0081
is arithmetic on means already present in `results/summary_budget.csv`
(0.0177 - 0.0096) and already reported. The only quantity computed for this
decision was the standard error, which is a precision property of the design and
carries no information about direction or magnitude.

**Consequence for Chapter 5.** The 46% token-reduction headline is withdrawn.
D-018 establishes that A at T = 2000 is itself non-inferior to A at T = 4000
(-0.003), so the B@2000 against A@4000 comparison reflects the task saturating
above 2,000 tokens rather than a property of Pipeline B. Saturation is reported
separately in 5.4 as a characteristic of the problem, with the 34% saturated
share at T = 4000. The author fixed this framing on 2026-10-31.

**Consequence for Chapter 6.** The resolution limit above is recorded as a
quantified limitation and as future work, replacing a bare statement that the
comparison was not tested.
