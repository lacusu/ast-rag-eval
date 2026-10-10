# Token-Efficient Code Generation: AST Parsing vs. Standard RAG

Implementation for the MSc thesis evaluating whether recursive AST chunking
reduces the token footprint of repository-level code completion without
sacrificing accuracy, benchmarked on RepoBench v1.1 (Python).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On Apple Silicon, `mlx-lm` installs automatically. Verify the GPU path works:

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
| 3a | `python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --retrieval-only` | `results/pipeline_*.retrieval.jsonl` — minutes, no LLM |
| 3b | `caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_{a,b} --k 1,5,20` | `results/pipeline_*.jsonl` complete |
| 4 | `python scripts/04_analyze.py` | `results/summary.csv` and the figure exist |

Step 2 uses a stub generator, so it runs without downloading the model. Build
and debug the whole harness there first.

### Why step 3 is split in two

Retrieval accuracy (RQ1) and token footprint (RQ2) need no LLM at all — only
chunking, embedding and search. That half of the thesis runs over the **full**
k-sweep in minutes. Only completion accuracy (RQ3) needs generation, so it runs
on a narrower sweep. Together with the decode-time stop at the first newline,
this roughly halves the machine time for the whole study.

The two modes write to separate files so resume stays correct: a retrieval-only
record must never make the runner think the generation work for that key is
done. Both are **resumable** — re-run the same command and completed
`(instance, pipeline, k)` results are skipped.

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
which chunker produced them. That is what lets the thesis claim the chunking
strategy is the sole independent variable — and it is worth saying explicitly
in the Methodology chapter.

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
If you change one pipeline's config, that test fails. Keep it that way — an
examiner's first question will be whether AST only won because it retrieved more.

The `k`-sweep in `configs/base.yaml` exists for the same reason: it lets you
compare accuracy **at matched token budgets** rather than at matched `k`, which
turns a single contested number into a Pareto curve.

## Descoping

Both levers are one-line edits in `configs/base.yaml`:

```yaml
dataset.sample_size: 2000   ->  1000   # halves wall-clock
retrieval.k_values: [1,3,5,10,20] -> [1,5,20]   # 5 points -> 3
```

Nothing else changes. Results already written are still valid; the runner just
stops producing new ones for the removed configurations.

## Evidence

`results/` is deliberately **not** gitignored. Commit every run, including
pilots and failures — the appendix showing that a 100-instance pilot predicted
the full run is persuasive. `docs/DECISIONS.md` is the Methodology chapter in note
form; `NEXT.md` holds one line so the next session starts in five minutes.
