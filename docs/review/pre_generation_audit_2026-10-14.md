# Pre-generation audit — 2026-10-14

Full scan of the harness against the research proposal
(`docs/ResearchProposal_VoDucHuy.pdf`, August 2026), done before the ~31 h
generation sweep. Generation is the expensive step, so the aim is to change
everything that would force a generation re-run now, while re-runs are cheap.

Scope: every file in `src/`, `scripts/`, `configs/` and `tests/`, plus
`README.md`, `docs/` and the thesis skeletons, all read against proposal §3
(RQs), §7 (methodology, metrics) and §9.3 (risks). Checks that needed data
were run on the real dataset, model and tokenizer. One 100-generation scratch
experiment was run; its output is in the scratchpad, not `results/`, and it is
not thesis evidence.

Each finding says whether it would force a generation re-run if fixed later.

**Status (2026-10-14):** the author adopted all of A, B, C and D. The
implementations are D-014 (A1), D-015 (A2–A4), D-016 (D) and D-017 (B), plus
the doc updates (C). See CHANGELOG 2026-10-14 (16).

---

## A. Decide before generation (fixing later means re-running generation)

### A1. The prompt omits information RepoBench supplies and the proposal names
The prompt holds only the retrieved chunks and `cropped_code`. It does not
include:
- `import_statement`. The proposal's schema lists it (Table 7.1), and §7.2's
  preprocessing step resolves import paths "to aid the retriever". D-002 found
  that the `context` items match the file's imports one for one, so the imports
  tell the model which cross-file names exist.
- the current file's path (`file_path`);
- the real snippet paths. Breadcrumbs use placeholders like `context_3.py`
  (review finding F4) instead of `src/losses/bce.py`, which `context[i].path`
  provides.

**Evidence (scratch, n = 50, T = 2,000, same instances as the pilot):**
| | EM old → new | ES old → new | ES better / worse | prompt tokens | s per record |
|---|---|---|---|---|---|
| A | 0.10 → 0.14 | 0.354 → 0.454 | 23 / 9 | 2,435 → 2,660 | 7.8 → 8.2 |
| B | 0.10 → 0.12 | 0.371 → 0.433 | 20 / 6 | 2,457 → 2,680 | 8.1 → 8.8 |

The variant changed paths and imports together, so their effects are not
separated. On these 50 instances A gained more than B. That is too small a
sample to read anything into, but it means the change is not neutral between
the pipelines, and it must be made before the real run, not after.

**Cost if adopted:** real paths change the embedded text, so all four
retrieval files must be re-run (~4 h, Mac usable lightly). The 300 pilot
generation records move to `results/pilot/`. Generation becomes ~7% slower
(~33 h instead of ~31 h). Gold matching must then use the snippet index stored
in `Chunk.meta`, because several snippets can share one path.

### A2. The model's raw output is not stored
Records keep only the post-processed line. Any later fix to post-processing
(D-013 was one) would force a generation re-run. Storing the raw output makes
such fixes recomputable. Cost: a few hundred bytes per record.

### A3. Useful per-instance fields are not stored
`level`, `created_at`, `gold_snippet_index` and the snippet count are missing
from the records. They can be recovered by re-joining on the seeded sample, but
storing them now removes that fragility. They are needed for the by-difficulty
and contamination analyses in the Discussion.

### A4. Reproducibility pins are missing for a multi-day run
- The models, the embedder (including jina's remote code) and the dataset are
  loaded by name, with no revision recorded. A Hub update during the 31 h run
  could change results part-way through. Run with `HF_HUB_OFFLINE=1`, which
  was verified to work from the local cache, and record the snapshot hashes:
  Qwen tokenizer `c03e6d35…`, MLX model `b292f3cb…`, dataset `8a7cf0c8…`.
- `requirements.txt` has version floors only. Add a `pip freeze` lock file.

---

## B. Fix now; no re-run needed (analysis and reporting)

- **B1. `parse_failures` (88) counts empty snippets, not syntax errors.** On the
  full sample: 22,128 snippets, 88 empty, 12 with tree-sitter `has_error`. The
  thesis must not report 88 as parse failures. Count the two separately.
- **B2. Syntactic validity understates Pipeline B.** `chunkstats` parses
  `chunk.text`, whose first line has lost its original indentation, so split
  and merged chunks fail with "unexpected indent". Restore the first line's
  column before parsing.
- **B3. The edit-similarity docstring says "as used by RepoBench".** The code
  implements the proposal's Eq. 2 (Levenshtein distance / max length), which is
  correct for this thesis. RepoBench's own scorer uses an indel ratio
  (`fuzz.ratio`). Fix the docstring, and optionally also report the RepoBench
  form so the numbers can be compared with the literature.
- **B4. TER and accuracy-per-1k are missing from the budget summary.** They are
  the proposal's §7.4 Eq. 3 and RQ2's metric.
- **B5. RQ3 asks whether B keeps A's accuracy "on a significantly reduced
  context budget".** The budgets 1,000/2,000/4,000 are a factor of 2 apart,
  so the analysis can pair B at T with A at 2T on the same instances
  (non-inferiority). Add it. The margin is the author's decision.
- **B6. A bootstrap p of 0 is printed as `0.0000`.** Report it as
  `< 1/n_resamples`.
- **B7. The parity test does not check `retrieval.budgets`, the tokenizer or the dataset block.**
- **B8. Saturation.** At T = 4,000, 34% of instances retrieve their entire
  pool in both pipelines (16% at 1,000, 25% at 2,000). Those instances cannot
  differ in content. Report the share, and add the analysis restricted to
  non-saturated instances.

## C. Documents out of date
- README run order (`--k 1,5,20`, descoping), the `03_run_benchmark.py`
  docstring, and `01_measure_throughput.py` (projects with `k_values`).
- ARCHITECTURE: §2 module table, §5 data flow (k-loop only), §6 and §7
  (budgets), §8 headline (now D-011), and §10 open questions (D-002 is
  "unresolved"; `min_chunk_tokens` and query construction are still open).

## D. Departures from the proposal not yet recorded in DECISIONS.md
The Methodology must justify each one.

| Proposal | Implemented | Recorded? |
|---|---|---|
| vLLM + 4-bit AWQ, 24 GB GPU (§7.3 Step 4) | MLX 8-bit on M4 Pro | D-001 |
| Top-K search (§7.3 Step 5) | Token-budget selection + k-sweep | D-005, D-011 |
| ChromaDB collections per pipeline (§7.3 Steps 1–3) | Exact in-memory cosine search | ARCHITECTURE only |
| LangChain orchestration (§7.3, §8.2) | LangChain splitter only; plain Python loop | no |
| Preprocessing: blank lines, import paths, binary files (§7.2) | Not done; the pool is pre-segmented (D-002) | no |
| Docker environment (§9.1) | venv on Python 3.13 | ARCHITECTURE only |
| Skip malformed files (§9.3) | Line-split fallback, keeps content | code + ARCHITECTURE |
| Top-P 1.0, temperature 0 | Greedy sampler (equivalent) | no |
| Contamination risk "Low" (§9.3) | RepoBench v1.1 `created_at` is late 2023; Qwen2.5-Coder was released in late 2024, so overlap is plausible | no; it is a limitation |

## E. Checked and sound
- Isolation: only the two chunker files differ; budget selection is
  downstream, configured in `base.yaml`, and does not branch on pipeline.
- Proposal match: RepoBench v1.1 Python `cross_file_first`, 2,000 instances
  (seed 42); RecursiveCharacterTextSplitter at 500 tokens with 50 overlap;
  tree-sitter with class/function/module scopes; jina-embeddings-v2-base-code;
  Qwen2.5-Coder-7B-Instruct; greedy decoding; EM (Eq. 1), ES (Eq. 2) and TER
  (Eq. 3) as defined.
- Token counts: the HF and MLX tokenizers encode identically (0 differences
  over 1,073 texts).
- Determinism: A's retrieval re-run was identical. Budgets are never exceeded.
  Budget records equal the k-sweep at the same chunk count (6,499 cases).
  Resume survived a real kill.
- Statistics: exact McNemar, paired bootstrap, Holm (D-012).
