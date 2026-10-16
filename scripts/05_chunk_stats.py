#!/usr/bin/env python3
"""Chunk-statistics table on the full sample, both pipelines. No model, no embedding.

Chunks every instance exactly as `src/runner.py` does (same sample, same paths,
same chunker config) and summarises what each chunker produced: chunk sizes,
counts per instance and per snippet, how often a snippet is split, how often
the gold snippet is split, node types, and syntactic validity (D-017).
A few minutes per pipeline; runs offline.

    python scripts/05_chunk_stats.py
    python scripts/05_chunk_stats.py --limit 50     # quick check, saves nothing

Writes results/chunk_stats.csv (one row per pipeline) and
results/chunk_stats.json (the same plus node-type counts and chunker counters).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

if "--online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.chunkers import build_chunker
from src.chunkstats import summarise
from src.config import load_config
from src.data import context_paths, context_snippets, load_instances
from src.runner import snippet_path
from src.tokens import TokenCounter

RESULTS = Path("results")
# ast.parse warns about invalid escapes inside chunk text; that is the code
# being measured, not a problem with this script.
warnings.filterwarnings("ignore", category=SyntaxWarning)


def _dist(values, prefix: str) -> dict:
    v = np.asarray(values, dtype=float)
    return {f"{prefix}_mean": float(v.mean()), f"{prefix}_median": float(np.median(v)),
            f"{prefix}_p90": float(np.percentile(v, 90)), f"{prefix}_max": int(v.max())}


def pipeline_stats(pipeline: str, limit: int | None) -> dict:
    cfg = load_config(pipeline)
    counter = TokenCounter(cfg["tokenizer"]["name"])
    chunker = build_chunker(cfg, counter)

    all_chunks, per_instance, per_snippet, pool_tokens, gold_split = [], [], [], [], []
    n_instances = n_snippets = 0
    for row in tqdm(load_instances(cfg, limit=limit), desc=pipeline):
        snippets = context_snippets(row)
        if not snippets:                     # the runner skips these too
            continue
        paths = context_paths(row)
        gold = row.get("gold_snippet_index")
        chunks, sizes, gold_n = [], [], None
        for si, snippet in enumerate(snippets):
            path = (paths[si] if si < len(paths) else "") or snippet_path(si)
            got = chunker.chunk(snippet, file_path=path)
            if snippet.strip():
                sizes.append(len(got))
            if gold is not None and si == int(gold):
                gold_n = len(got)
            chunks.extend(got)
        if not chunks:                       # ... and these (all snippets empty)
            continue
        n_instances += 1
        n_snippets += len(snippets)
        per_snippet.extend(sizes)
        if gold_n is not None:
            gold_split.append(gold_n > 1)
        all_chunks.extend(chunks)
        per_instance.append(len(chunks))
        pool_tokens.append(sum(c.n_tokens for c in chunks))

    s = summarise(all_chunks)
    # tokens_* above count the rendered chunk (breadcrumb line included), which
    # is what is embedded and budgeted. The 500-token chunking limit applies to
    # the body alone, so check that separately.
    body = [counter.count(c.text) for c in all_chunks]
    s["body_tokens_max"] = int(max(body))
    s["body_over_limit"] = int(sum(b > cfg["chunking"]["max_chunk_tokens"] for b in body))
    node_types = s.pop("node_types")
    out = {"pipeline": pipeline, "n_instances": n_instances, "n_snippets": n_snippets,
           **s,
           **_dist(per_instance, "chunks_per_instance"),
           **_dist(pool_tokens, "pool_tokens"),
           "chunks_per_snippet_mean": float(np.mean(per_snippet)),
           "snippets_split_share": float(np.mean([n > 1 for n in per_snippet])),
           "gold_split_share": float(np.mean(gold_split)) if gold_split else float("nan")}
    extra = {"node_types": node_types}
    if hasattr(chunker, "error_trees"):
        extra["chunker_counters"] = {"parse_failures": chunker.parse_failures,
                                     "empty_sources": chunker.empty_sources,
                                     "error_trees": chunker.error_trees}
    return out, extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="override sample size")
    ap.add_argument("--online", action="store_true", help="allow Hugging Face downloads")
    args = ap.parse_args()

    rows, full = [], {}
    for pipeline in ("pipeline_a", "pipeline_b"):
        row, extra = pipeline_stats(pipeline, args.limit)
        rows.append(row)
        full[pipeline] = {**row, **extra}

    df = pd.DataFrame(rows)

    print(df.set_index("pipeline").T.to_string(float_format=lambda x: f"{x:,.3f}"))
    for p in full:
        top = list(full[p]["node_types"].items())[:8]
        print(f"\n{p} node types (top 8): {top}")
        if "chunker_counters" in full[p]:
            print(f"{p} chunker counters: {full[p]['chunker_counters']}")
    if args.limit:                           # a partial sample is not evidence
        print("\n--limit: nothing saved")
        return
    df.to_csv(RESULTS / "chunk_stats.csv", index=False)
    (RESULTS / "chunk_stats.json").write_text(json.dumps(full, indent=2))
    print(f"\nsaved -> {RESULTS / 'chunk_stats.csv'}, .json")


if __name__ == "__main__":
    main()
