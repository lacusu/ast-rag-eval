# Execution Plan — Token-Efficient Code Generation: AST Parsing vs. Standard RAG

**Author:** Huy Vo Duc
**Planned on:** 20 September 2026
**Submission date:** 30 November 2026 (fixed) — targeting Friday 27 November
**Time remaining:** 8 working weeks, from Monday 5 October
**Available time:** 2 h per weekday evening, 8 h Saturday, 8 h Sunday — 26 h per week, 234 h total
**Compute decision:** fully local — MacBook Pro, Apple M4 Pro, 48 GB unified memory
**Revised:** 4 October 2026 (implementation-first; repository scaffolded and committed)

---

## 1. Where the project actually stands

The proposal's timeline put Phase 1 (environment, dataset, literature draft) at 17 August – 6 September and Phase 2 (baseline RAG pipeline) at 7–27 September. The working folder is empty and no code exists, which means the project is roughly five weeks behind its own schedule with a fixed deadline and nine working weeks left. Crucially, the proposal's schedule was also written as though the work were full-time. It is not: this is a part-time thesis built around a full-time job, at 26 hours per week. Rebuilding the plan on that budget is not pessimism, it is the only way the remaining dates mean anything.

Four changes make the remaining nine weeks work. First, the riskiest unknowns are pulled forward into week one as deliberate spikes instead of being discovered in week six. Second, thesis writing runs in parallel with engineering from week two rather than being stacked at the end, because a writing phase that only starts after the results are in is the most common way a fixed-deadline thesis fails. Third, work is assigned by the shape of the time available — deep engineering to the eight-hour weekend blocks, writing to the two-hour weekday evenings — because a two-hour evening is not a small weekend, it is a different kind of time. Fourth, the experiment is designed so that a smaller, cleaner run still produces a defensible thesis — the sample size and the number of retrieval configurations are the dials you turn when time runs short, not the quality of the comparison.

Do not hide the slip from your supervisor. A thesis that reports planned versus actual timeline in its reflection section, with an honest account of what caused the variance, reads as competent project management. A thesis that quietly presents the original Gantt chart as though it happened does not.

---

## 2. The four things that can sink this thesis

These are ranked by how likely they are to cost you weeks, and every one of them is resolvable in week one if you go looking. They are the reason week one is a de-risking week rather than a building week.

**What exactly gets chunked.** This is the single biggest hidden assumption in the proposal. `tianyang/repobench_python_v1.1` ships each instance with a `context` field that is already a list of candidate cross-file snippets, plus a `gold_snippet_index` marking the correct one. If the candidate pool is given to you, then "retrieval" means ranking a supplied pool, and your AST chunker has nothing to chunk except those snippets — which are already function- and class-shaped, largely erasing the effect you want to measure. The alternative is to clone the source repositories from GitHub and build both indexes over real repository files, using RepoBench only for the completion targets and ground truth. That is the honest version of the experiment and the one that answers your research questions, but it costs you a repository-cloning and version-pinning step you have not budgeted for, and some repos will have moved or disappeared since 2023. Resolve this on day one by downloading the dataset and reading ten instances by hand. Whichever way it goes, the answer changes your Methodology chapter, so you need it before you write anything.

**Fairness of the comparison.** An examiner's first attack will be that AST chunking only looks better because it retrieved a different amount of text. Fixed top-*k* retrieval gives Pipeline A and Pipeline B different token budgets, because AST chunks vary in size while character chunks do not. The defence is to sweep *k* across several values for both pipelines and plot accuracy against mean context tokens as a curve, then compare the two curves at matched token budgets. This turns a single contested number into a Pareto frontier, which is both a stronger result and a better figure. Design the harness for this from the start; retrofitting it later means re-running everything.

**Oversized AST nodes.** A naive recursive extractor that emits one chunk per `class_definition` will produce chunks of two thousand lines for large classes and three lines for trivial helpers. Both are useless for retrieval, and the large ones will blow past the embedding model's window. Pipeline B needs a size budget with two behaviours: split a node that exceeds the budget by descending into its children, and greedily merge adjacent sibling nodes that fall well under it. This is what "recursive AST chunking" actually means in the literature you cite, and omitting it is the difference between a pipeline that works and one that produces noise.

**Wall-clock, not memory.** Running locally on 48 GB removes the out-of-memory risk almost entirely, but it replaces it with a throughput constraint: the full sweep is measured in days of machine time, not hours, and the machine is also your development laptop. The harness must therefore be resumable — write results incrementally to disk keyed by instance and configuration, and make the runner skip what it has already completed — so an interrupted run resumes instead of restarting. Measure real throughput in week one so the schedule is built on a number rather than a guess.

---

## 3. Compute: running entirely on the M4 Pro

**Decision made 27 September: the whole study runs locally.** An M4 Pro with 48 GB of unified memory is comfortably sufficient for every component of this experiment, and local execution is the better choice here for reasons beyond cost — no session drops, no hourly meter discouraging re-runs, and complete control over the software stack for the reproducibility claim.

**Memory is not the constraint.** Qwen2.5-Coder-7B-Instruct occupies roughly 4.3 GB at 4-bit, 8 GB at 8-bit, and around 15 GB at bf16. All three fit with substantial room left for macOS, the embedding model, ChromaDB and your editor. This is a genuine methodological upgrade over the proposal: the 4-bit AWQ specification existed only to squeeze the model into 24 GB of VRAM, a constraint that does not apply here. Running at 8-bit or bf16 removes aggressive quantization as a confound entirely, and you can say so in the Methodology chapter. Run 8-bit as the primary configuration — near-lossless quality at roughly half the memory traffic of bf16, which matters for throughput.

**The stack must change, and the thesis must say so.** vLLM does not run on Apple Silicon GPUs, and AWQ is a CUDA-specific kernel format; neither is available on this machine. Replace them with MLX (`mlx-lm`, Apple's own framework, with the `mlx-community` conversions of Qwen2.5-Coder-7B-Instruct) or with llama.cpp/Ollama using GGUF weights. MLX is the cleaner choice for a thesis because it is first-party, actively maintained, and its quantization scheme is straightforward to describe. Update the Methodology and the Risk Matrix to match — do not leave the proposal's vLLM and AWQ paragraphs in place describing infrastructure you did not use. The substitution is easy to justify: the Scope chapter already states that the generator is deliberately frozen and that the study isolates the retrieval architecture, so the serving runtime is an implementation detail provided it is documented and held constant across both pipelines.

**Throughput is the real constraint, and you must measure it this week.** The workload is prefill-heavy and generation-light: prompts of roughly two to eight thousand tokens, outputs of a few dozen. On an M4 Pro you should expect prefill in the high hundreds of tokens per second and generation in the tens, which puts a single instance somewhere around five to ten seconds. That implies roughly nine to twelve hours for one full pass over 2,000 instances across both pipelines, and on the order of two days for a five-point *k*-sweep. Those are estimates, not measurements. Download the model, run twenty real RepoBench prompts end to end, and compute the actual figure before week five — the entire benchmark schedule depends on it, and if the number comes back materially worse than this, the descope ladder in section 8 is what you reach for.

**Operational notes.** Keep the laptop on mains power and use `caffeinate -dims` to prevent sleep during long runs. Expect sustained fan noise and some thermal throttling on multi-hour runs; this affects wall-clock, not correctness. Leave around 10 GB of headroom so macOS never starts swapping, because once unified memory is tight, throughput collapses. Greedy decoding gives deterministic output for a fixed model file and batch size, so pin the batch size, record the exact model repository and revision, and note in the Methodology chapter that determinism is conditional on those settings.

**One opportunity worth noting.** 48 GB also fits Qwen2.5-Coder-14B at 8-bit and the 32B variant at 4-bit. A secondary run at a larger model scale, asking whether the AST advantage persists as the generator gets stronger, would be a genuinely valuable addition to the Discussion chapter. Treat it strictly as week-seven work if the main benchmark is complete and analysed — it is a bonus contribution, never a reason to delay the core comparison.

---

## 4. The time budget

Nine weeks at 26 hours gives you **234 hours**, and the work in front of you is roughly 190 hours: about 100 hours of engineering and about 90 of writing. That leaves somewhere near 18% slack, which is thin for a project with this many unknowns still open. It fits, but only if you make the descope decisions in section 8 early and unsentimentally rather than trying to be heroic in week eight. Assume now that you will lose one weekend somewhere to illness, work or family, and plan as though 208 hours is the real number.

**Machine time is not your time, and this is the plan's biggest lever.** The decision to run locally means the benchmark costs you almost no human hours. A two-day sweep launched on Monday morning before work grinds away while you are at the office and while you sleep; your involvement is five minutes a day checking that it is still alive. Structure every session around this: end each weekend by launching whatever can run unattended, so the machine works through the week that follows. A run you forget to start on Sunday night costs you a week you cannot get back. The laptop stays usable for writing while inference runs — it is GPU-bound and you have memory to spare — so a running benchmark is not a reason to stop working.

**Match the task to the block.** Two-hour weekday evenings are good for writing prose, reading papers, small self-contained code changes, reviewing results and fixing one known bug. They are bad for anything requiring you to rebuild a large mental model, because you will spend forty minutes of a hundred-and-twenty-minute session just getting back in. Eight-hour weekend blocks are the only time to build Pipeline B, the evaluation harness, or anything else with real design content. The default rule is therefore **weekends engineer, weekdays write** — with weekday evenings borrowed for engineering during the first four weeks, when the build is heaviest.

**Protect the restart cost.** End every single session by writing one line at the top of your decisions log saying exactly what the next action is — not "continue Pipeline B" but "add the sibling-merge branch to `ast_chunker.py:merge_small_nodes`, tests are already failing at line 40". At two hours a night, the difference between starting in five minutes and starting in thirty is roughly twenty percent of your entire remaining capacity.

---

## 5. The eight-week schedule — implementation first

The plan is now split cleanly: **build until 1 November, write from 2 November.**
This is a deliberate bet, and it is survivable for exactly one reason — the
benchmark runs unattended. The code freezes on 1 November, the sweep launches on
2 November and grinds through that week while you write, so the four writing
weeks are not waiting on anything.

The bet fails if implementation overruns. **1 November is absolute.** If the
pipelines are not producing results by then, you submit with whatever results
exist and write the shortfall up as a limitation, because four weeks is the
minimum in which a full thesis document can be written at 26 h/week.

One obligation survives into the build phase: **fifteen minutes at the end of
every coding session, writing into `DECISIONS.md`.** That is not thesis writing
and it is not optional. By week six you will not remember why you chose a
500-token budget or how many files failed to parse, and reconstructing it will
cost far more than the fifteen minutes. The log is the Methodology chapter in
note form.

| Week | Dates | Weekday evenings (10 h) | Weekend (16 h) | Gate |
| --- | --- | --- | --- | --- |
| 1 | Oct 5 – 11 | Install deps; `00_inspect_dataset.py`; **answer D-002**; `01_measure_throughput.py`; fill D-003 | `02_smoke_test.py` green with the stub, then `--real`; fix whatever breaks | **G1:** both pipelines score one instance end to end |
| 2 | Oct 12 – 18 | Chunk-statistics table for both pipelines; inspect 20 AST chunks by hand for syntactic integrity | 100-instance pilot, both pipelines; verify the numbers are sane, not just present | **G2:** pilot results plausible and explainable |
| 3 | Oct 19 – 25 | Fix whatever the pilot exposed; tune `min_chunk_tokens` if the chunk stats look wrong | 300-instance pilot across the full *k*-sweep; confirm wall-clock projection holds | **G3:** projected full-run time confirmed against measurement |
| 4 | Oct 26 – Nov 1 | Harden: resumability tested by killing a run mid-flight; `04_analyze.py` runs on pilot data | Reproducibility check from a clean clone. **CODE FREEZE Sunday 1 Nov** | **G4:** frozen, and a full run launches cleanly |
| 5 | Nov 2 – 8 | **Launch the full sweep Monday 2 Nov before work.** Write Methodology from `DECISIONS.md` | Run completes; analysis, paired statistics, figures | **G5:** raw results and figures exist |
| 6 | Nov 9 – 15 | Results chapter, written from the figures | Introduction, Background, Literature Review (reuse the proposal's) | **G6:** three chapters drafted |
| 7 | Nov 16 – 22 | Discussion chapter | Conclusion; assemble full draft. **Send to supervisor Sunday 22 Nov** | **G7:** supervisor has the complete draft |
| 8 | Nov 23 – 29 | Revise on feedback; abstract; appendices; references | Proofread, formatting, plagiarism check. **Submit Friday 27 Nov** | **G8:** submitted |

Two things to be clear-eyed about. The supervisor draft has slipped from 15 to
22 November, which leaves them under a week to respond — email them now to agree
that date, rather than discovering in November that they needed two weeks. And
holding the full 2,000-instance, five-point design means there is no slack left
in the build phase; the descope levers in section 8 are one-line config edits
precisely so you can pull them on any Sunday a gate is missed, without a rewrite.

---

## 6. What to build, concretely

This now exists in the repository. The structure below is what was built; the README holds the run order and the fairness notes.

```
LJMUThesis/ast-rag-eval/
  src/
    ingest/      loaders, sanitisation, repo resolution
    chunkers/    base.py, character.py, ast_chunker.py
    index/       embedding + ChromaDB wrappers
    retrieve/    retriever, top-k sweep
    generate/    LLM client (swappable: vLLM | hosted API)
    eval/        em.py, es.py, ter.py, stats.py
    runner.py    resumable experiment loop
  configs/       pipeline_a.yaml, pipeline_b.yaml, sweep.yaml
  data/          dataset cache (gitignored)
  results/       per-run CSV + JSONL (committed — this is your evidence)
  notebooks/     analysis and figures
  thesis/        chapter drafts
  README.md      reproduction instructions
```

The chunker interface should be a single abstract method taking a source file and returning a list of chunks with text, file path, byte offsets and a node-type label. Both chunkers implement it. Everything downstream — embedding, indexing, retrieval, prompting, generation, scoring — is shared code used identically by both pipelines. That shared-code property is what lets you claim in the Methodology chapter that the chunker is the sole independent variable, and it is worth stating explicitly in the thesis.

Hold these constant across both pipelines and list them in a table in the Methodology chapter: embedding model and revision, vector store and distance metric, prompt template, model and revision, decoding parameters, random seeds, and the file-path breadcrumb prepended to every chunk. That last one matters — if you prepend file and class context to AST chunks to help retrieval, prepend the file path to character chunks too, otherwise you are measuring metadata rather than structure.

**Pin down TER before you run anything.** The proposal defines it loosely. Give it an explicit formula, and report its inverse alongside it — accuracy per thousand context tokens is more intuitive for a reader and harder to misread than a ratio where lower is better. Report both, define both in the Methodology chapter, and never report a bare TER without the underlying accuracy and token numbers beside it.

**Plan the statistics now, not in week six.** You will have 2,000 paired observations, so use paired tests: McNemar's test on the binary exact-match outcomes, a paired bootstrap for the difference in mean edit similarity, and bootstrap confidence intervals on every headline number. A results chapter that says "AST chunking improved edit similarity by 3.1 points (95% CI 1.4–4.8, paired bootstrap, n=2000)" is the difference between a pass and a distinction. One that says "AST chunking scored 3.1 points higher" invites the examiner to ask whether that is noise.

---

## 7. Evidence to accumulate as you go

The project description asks for real development evidence, and evidence is much easier to collect continuously than to reconstruct. Commit daily, even for small changes, and write commit messages a reader can follow. Tag a release at each gate so the history has visible milestones. Keep every results file under version control, including the failed and pilot runs — a thesis appendix showing that your pilot on 100 instances predicted the full run is genuinely persuasive. Keep a short running log, one paragraph per working session, recording what you tried and what happened; it becomes your reflection chapter almost verbatim. Record the chunk statistics for both pipelines — count, mean and median size, size distribution, node-type breakdown — because that table alone is a real finding about how the two strategies differ before any accuracy is measured.

---

## 8. Descope ladder

The trigger is simple and you check it every Sunday evening: **if you end a weekend without having hit that week's gate, take the next step down this ladder on the spot.** Do not wait to see whether next week goes better, because at 26 hours a week you cannot absorb a lost week by working harder — the hours do not exist. Each step below preserves a defensible thesis.

Reduce the evaluation sample from 2,000 to 1,000 instances; with paired testing this still gives ample statistical power, and it halves a two-day sweep to one day, which buys back real calendar. Then cut the *k*-sweep from five points to three, keeping the smallest, middle and largest budgets so the curve still exists. Then drop the retrieval-only exact-match analysis and report end-to-end completion quality alone, which still answers research questions two and three. Then, if you are truly out of time, run a single matched-budget comparison at one *k* per pipeline, chosen so the mean token counts are within ten percent of each other, and state the limitation explicitly.

What you must never cut: the paired statistical testing, the token accounting, and the complete thesis document. A thesis with 500 instances, honest confidence intervals and a full write-up passes. A thesis with 2,000 instances and no discussion chapter does not.

---

## 9. This week, in order

**Monday to Friday, two hours each (10 h).** Monday: create and commit the repository skeleton, so the git history starts this week. Tuesday: install `mlx-lm` and pull the 8-bit Qwen2.5-Coder-7B-Instruct conversion — start the download at the beginning of the session and do other work while it runs. Wednesday: time twenty real RepoBench-sized prompts, record prefill and generation tokens per second separately, multiply out the projected full-run wall-clock and write it into the decisions log. Thursday: download `tianyang/repobench_python_v1.1` and get the sample split loading in a notebook. Friday: read five full instances end to end, slowly.

**Saturday (8 h).** Read five more instances, then answer in writing the question that shapes everything downstream: is the `context` field a supplied candidate pool, or raw repository text you must chunk yourself? Decide on that basis whether Pipeline B chunks supplied snippets or cloned repositories, and write the decision with its justification into the decisions log — that text becomes Methodology prose later, so write it properly the first time.

**Sunday (8 h).** Build the thinnest possible vertical slice: one instance, a stub chunker that splits on blank lines, real embeddings, real retrieval, real generation, a real edit-similarity score printed to the console. When that prints a number you have hit Gate 1, and every week afterwards is replacing stub components inside a harness that already works. Finish the session by writing tomorrow's first action at the top of the decisions log.

Send your supervisor a short note this week confirming the 30 November date and flagging the revised phase plan, particularly the move from vLLM/AWQ on a rented GPU to MLX on local Apple Silicon. Getting that agreed now costs you one email and removes an argument in November.

## 10. Machine load per step (measured 2026-10-11)

Durations come from D-003: measured throughput, plus a 40-instance
retrieval-only timing. **Heavy** means the GPU is saturated. Avoid other GPU
work while it runs: it slows the run and distorts the recorded `gen_seconds` /
`chunk_seconds`. Light work like browsing and writing is fine but still adds
noise. Use `caffeinate -dims` for anything longer than an hour.

| Step | When | Machine load | Machine time | Your effort |
|---|---|---|---|---|
| `02_smoke_test.py` (stub, then `--real`) | Week 1 | Light, then ~9 GB for a minute | ~1 min + ~2 min | 15 min, or a few hours if it breaks |
| Retrieval-only, A + B, 2,000 instances, k = 1,3,5,10,20 | Week 1–2 | **Heavy** (embedding on GPU) | **~2.3 h** (≈1.1 h per pipeline) | 10 min to launch and check |
| Chunk-stats table, inspect 20 AST chunks | Week 2 | Light | minutes | 3–4 h reading |
| 100-instance pilot with generation, k = 1,5,20, A + B | Week 2 | **Heavy**, ~9.5 GB | **~1.5 h** | 1–2 h sanity-checking |
| 300-instance pilot, full k-sweep (1,3,5,10,20) | Week 3 | **Heavy** | **~7 h**, overnight (~4.5 h if k = 1,5,20 only) | 1–2 h checking the projection |
| Resumability test (kill mid-run, restart) | Week 4 | Heavy for ~10 min | ~30 min | 30 min |
| Clean-clone reproduction (fresh venv, tests, e2e, smoke) | Week 4 | Moderate (downloads ~2 GB of packages; models are cached) | ~20 min | 30 min |
| **Full sweep**: retrieval A + B, then generation k = 1,5,20 | Mon 2 Nov | **Heavy, continuous** | **~2.3 h + ~30 h (25–35 h) ≈ 1.5 days** | 10 min to launch; check twice a day |
| `04_analyze.py` | After the sweep | Light | minutes | hours (figures, statistics) |
| Writing (weeks 5–8) | | None | — | most of the remaining hours |

The full sweep launched on Monday 2 Nov morning should finish around Tuesday
evening, 3 Nov. If it overruns 60 h, see D-006.
