# Harness validation — end-to-end dry run

**Run date:** 4 October 2026
**Command:** `python tests/e2e/run_e2e.py --n 60 --corpus large`

> **These are not thesis results.** The embedder is a hash function, the
> generator is a stub, and the instances are synthetic. What is real is the
> code: every module under `src/` executed unmodified. This run validates
> plumbing and chunking behaviour, nothing about model accuracy.

## What executed for real

`src/config.py`, `src/tokens.py`, both chunkers (including the full
select/split/merge path in `ast_chunker.py`), `src/index.py` cosine ranking,
`src/generate.py` prompt construction, all of `src/metrics.py`, all of
`src/stats.py`, and `src/chunkstats.py`. Faked: the Qwen tokenizer, tree-sitter
(substituted with Python's own `ast` behind a tree-sitter-shaped API), jina
embeddings, the LLM, and the RepoBench loader.

## Result 1 — syntactic integrity (the strongest finding)

| Pipeline | Chunks | Mean tokens | Chunks that parse standalone |
|---|---|---|---|
| A — character | 360 | 240.1 | **66.7%** (240/360) |
| B — AST | 600 | 134.6 | **100.0%** (600/600) |

A third of baseline chunks are syntactically broken — cut through the middle of
a function body. Every AST chunk parses. This is a direct measurement of the
proposal's "maintains syntactic integrity" claim rather than an assertion of it,
and it is produced by the production chunkers, so it should survive contact with
real data. `src/chunkstats.py::syntactic_validity` now computes it as a
first-class metric; report it in the Results chapter.

## Result 2 — matched-k comparison is actively misleading

At k=1 Pipeline B looks *worse* (ES difference −0.33, p<0.001). It is not worse;
it retrieved 36 tokens against the baseline's 166, because AST chunks are
smaller. Read at matched **token budget** instead:

| Target | Pipeline A | Pipeline B | Saving |
|---|---|---|---|
| Retrieval EM = 1.000 | 780 tokens (k=3) | 522 tokens (k=5) | **33% fewer tokens** |

That is the thesis result shape, and it is invisible at matched k. This run is
concrete evidence for why the Methodology chapter must specify the token-budget
curve rather than a single k.

## Result 3 — two design risks the run exposed

**The k-sweep saturates.** Once k exceeds the number of chunks available, larger
k returns the same context and the curve goes flat — here from k=10 for A and
k=20 for B. Check the real chunk-pool size per instance after `00_inspect_dataset.py`;
if pools are small, k=20 is wasted compute and should be dropped from
`configs/base.yaml`.

**Small context files collapse the experiment.** On the `--corpus small` run,
both pipelines produced *identical* chunk counts and token statistics, because
every snippet already fitted inside the 500-token budget. The two strategies
only diverge when source files exceed the chunk budget. This is the sharpest
possible statement of the D-002 risk: if RepoBench's `context` snippets are
small, pre-segmented candidates, this experiment measures nothing. Settle D-002
before building anything else.

## Result 4 — robustness confirmed

The statistics code handled both the degenerate case (zero variance, p=1.0, no
NaN and no exception) and the significant case (p<0.0001) correctly. Chunk
budgets were respected by both pipelines: zero chunks exceeded 115% of
`max_chunk_tokens`. The AST fallback path was exercised and preserved all source
content.

## Reproduce

```bash
python tests/e2e/run_e2e.py --n 60 --corpus large    # strategies diverge
python tests/e2e/run_e2e.py --n 60 --corpus small    # strategies collapse
python tests/e2e/run_e2e.py --n 60 --corpus mixed    # default
```

No model, no network, no GPU. Run it after any change to the chunkers.
