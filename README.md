# Token-Efficient Code Generation: AST Parsing vs. Standard RAG

A controlled experiment testing whether recursive AST (structure-aware)
chunking improves retrieval for repository-level code completion, and at what
token cost, compared with fixed-length character chunking. Both pipelines are
benchmarked on RepoBench v1.1 (Python) at matched token budgets.

**Status:** complete. All runs reported in `results/` cover 1,999 sampled
instances; the implementation is frozen (latest decision D-020 in `docs/DECISIONS.md`).

## Dataset

| | |
|---|---|
| Benchmark | RepoBench v1.1, Python, split `cross_file_first` |
| Hugging Face | [`tianyang/repobench_python_v1.1`](https://huggingface.co/datasets/tianyang/repobench_python_v1.1) |
| Official repository | [github.com/Leolty/repobench](https://github.com/Leolty/repobench) |
| Paper | Liu, T., Xu, C. and McAuley, J. (2024) "RepoBench: Benchmarking Repository-Level Code Auto-Completion Systems", *ICLR 2024*. [arXiv:2306.03091](https://arxiv.org/abs/2306.03091) |
| Sample | 2,000 instances drawn with seed 42 (`configs/base.yaml`); 1,999 evaluated, as the runner skips an instance with no cross-file context |

The dataset is downloaded by `datasets.load_dataset` on the first run
(`--online`); no copy is stored in this repository.

## Models

| Role | Model |
|---|---|
| Embedding (both pipelines) | [`jinaai/jina-embeddings-v2-base-code`](https://huggingface.co/jinaai/jina-embeddings-v2-base-code) |
| Generator and tokenizer | [`Qwen/Qwen2.5-Coder-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct), run locally as [`mlx-community/Qwen2.5-Coder-7B-Instruct-8bit`](https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-8bit), greedy, batch size 1 |

## Repository layout

| Path | Contents | Depends on |
|---|---|---|
| `src/` | chunkers, embedding, index, prompt, generation, metrics, statistics | — |
| `configs/` | `base.yaml` (everything held identical), `pipeline_a.yaml`, `pipeline_b.yaml` (the chunker only) | — |
| `scripts/00_` … `05_` | entry points, run in order | `src/`, writes `results/` |
| `tests/` | unit tests and an end-to-end dry run with fake models (`tests/e2e/`) | `src/` |
| `results/` | benchmark output, committed as evidence, plus earlier pilots in `results/pilot/` | — |
| `validation/` | dry-run artifacts from `tests/e2e/`; **not results**, never cite | — |
| `docs/` | architecture, decision log (D-001 … D-020), changelog, onboarding guide | — |

Every command below runs from a fresh clone: `src/`, `configs/` and `scripts/`
depend only on files in this repository (guarded by
`tests/test_project_boundary.py`).

## Setup

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The reported runs used Python 3.13 on Apple Silicon (macOS, MLX);
`requirements.lock.txt` pins the exact versions. On Apple Silicon, `mlx-lm`
installs automatically. Verify the GPU path works:

```bash
python -c "import mlx.core as mx; print(mx.default_device())"   # expect Device(gpu, 0)
```

## Run order

Run these in sequence. Each one has a definition of done.

| # | Command | Done when |
|---|---------|-----------|
| 0 | `python scripts/00_inspect_dataset.py --n 10` | D-002 answered in `docs/DECISIONS.md` |
| 1 | `python scripts/01_measure_throughput.py --n 20` | D-003 filled with measured numbers |
| 2 | `python scripts/02_smoke_test.py` | Both pipelines print chunk counts and an ES score |
| 2b| `python scripts/02_smoke_test.py --real` | Same, with the real model loaded |
| 3a | `python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --retrieval-only` | `results/pipeline_*.retrieval.jsonl`: k-sweep (secondary), ~1 h each, no LLM |
| 3b | `python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --retrieval-only --budgets` | `results/pipeline_*.budget.retrieval.jsonl`: token-budget sweep (primary, D-011), ~1 h each |
| 3c | `caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --budgets 1000,2000,4000` | `results/pipeline_*.budget.jsonl`: generation, ~16–17 h each |
| 4 | `python scripts/04_analyze.py` | `results/summary_budget.csv`, `results/summary.csv` and the figure exist |
| 5 | `python scripts/05_chunk_stats.py` | `results/chunk_stats.csv` and `.json`: chunk sizes, counts, splits, node types, syntactic validity; a few minutes, no model |

`03_run_benchmark.py` runs offline by default and appends a provenance line
(package versions, git commit, model and dataset snapshot hashes) to
`results/manifest.jsonl` (D-015). Pass `--online` only for the first download.
`requirements.lock.txt` is the exact environment the results came from.

Step 2 uses a stub generator, so it runs without downloading the model. Build
and debug the whole harness there first.

### Why step 3 is split in two

Retrieval accuracy (RQ1) and token footprint (RQ2) need no LLM at all — only
chunking, embedding and search. That half of the study runs over the full
k-sweep and all five token budgets in about an hour per sweep. Only completion
accuracy (RQ3) needs generation, so it runs on three budgets. Together with the decode-time stop at the first newline,
this roughly halves the machine time for the whole study.

The two modes write to separate files so resume stays correct: a retrieval-only
record must never make the runner think the generation work for that key is
done. Both are **resumable** — re-run the same command and completed
`(instance, pipeline, k or budget)` results are skipped.

## Tests

```bash
python -m pytest tests/ -v                            # unit tests
python tests/e2e/run_e2e.py --n 60 --corpus large     # full chain, no model needed
```

The end-to-end dry run executes every module in `src/` against fake
dependencies (`tests/e2e/fakes.py`) — no GPU, no model download, no network. Run
it after any change to the chunkers; it catches integration breakage in about
ten seconds instead of two hours into a benchmark. See `validation/REPORT.md`
for what the last run found.

## Architecture

The experimental control is structural: both pipelines share every component
except the chunker.

```
                      ┌──────────────────┐
  RepoBench instance ─┤  src/chunkers/   ├─ THE ONLY DIFFERENCE
                      │  character.py    │   Pipeline A: fixed 500-token slices
                      │  ast_chunker.py  │   Pipeline B: recursive AST nodes
                      └────────┬─────────┘
                               │  list[Chunk]
          ┌────────────────────┴────────────────────┐
          │  SHARED, IDENTICAL FOR BOTH PIPELINES   │
          │  embed.py → index.py → retrieve → prompt│
          │  → generate.py → metrics.py             │
          └─────────────────────────────────────────┘
```

Everything downstream of the chunker consumes `Chunk` objects and cannot tell
which chunker produced them. That is what makes the chunking strategy the sole
independent variable.

### The AST chunker has three parts, and all three matter

1. **Select** — function and class definitions become chunk units.
2. **Split oversized nodes** — a 2,000-line class is recursively descended into
   rather than emitted whole.
3. **Merge undersized siblings** — adjacent tiny nodes are packed up to the same
   budget, so the index is not flooded with three-line chunks.

Omitting (2) or (3) produces a pipeline that technically runs and quietly
performs badly. Both are covered by tests.

### Fairness

`tests/test_chunkers.py::test_pipeline_configs_share_the_same_token_budget`
asserts that both pipelines use the same chunk-token budget, the same embedding
model, the same generator, the same decoding settings and the same breadcrumbs.
If you change one pipeline's config, that test fails. Keep it that way — the
first question any reviewer asks is whether AST only won because it retrieved more.

For the same reason, the headline comparison gives both pipelines the **same
token budget** per instance (D-011): ranked chunks are taken until the next one
would overflow the budget. The `k`-sweep is kept as the secondary, matched-`k`
table, because B's smaller chunks make matched `k` unfair to it (D-005).

## Results

| File | What it holds |
|---|---|
| `results/summary_budget.csv` | primary table: both pipelines at matched token budgets 500–4,000 |
| `results/summary.csv` | secondary table: the matched-`k` sweep (k = 1, 3, 5, 10, 20) |
| `results/analysis_report.txt` | console output of `04_analyze.py`: summary tables, paired differences with 95% intervals, Holm-adjusted p-values, McNemar counts, non-inferiority |
| `results/pipeline_*.{retrieval,budget.retrieval,budget}.jsonl` | per-instance records, one line per instance and setting |
| `results/chunk_stats.{csv,json}` | chunk sizes, counts, splits, node types, syntactic validity |
| `results/fig_accuracy_vs_tokens.png` | retrieval accuracy against realised context tokens |
| `results/manifest.jsonl` | provenance of every run: package versions, git commit, model and dataset hashes |

`results/` is deliberately **not** gitignored: every run is kept, including
pilots, so any figure can be traced to the records that produced it.
`docs/DECISIONS.md` records why each design choice was made, and
`docs/CHANGELOG.md` what changed and when.
