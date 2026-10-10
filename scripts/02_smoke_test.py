#!/usr/bin/env python3
"""The vertical slice: ONE instance, both pipelines, end to end, scored.

Run this with the stub generator first (no model download needed) to prove the
harness works, then with --real to prove the model works. When this prints
numbers, Gate 1 is met.

    python scripts/02_smoke_test.py
    python scripts/02_smoke_test.py --real
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunkers import build_chunker
from src.chunkstats import summarise
from src.config import load_config
from src.data import context_snippets, gold_snippet, load_instances
from src.embed import Embedder
from src.generate import build_generator, build_prompt
from src.index import InMemoryIndex
from src.metrics import edit_similarity, retrieval_exact_match
from src.tokens import TokenCounter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="use MLX instead of the stub")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    base = load_config()
    row = load_instances(base, limit=1)[0]
    snippets = context_snippets(row)
    prefix = row.get("cropped_code") or ""
    reference = row.get("next_line") or ""
    gold = gold_snippet(row)

    print(f"repo      : {row.get('repo_name')}")
    print(f"file      : {row.get('file_path')}")
    print(f"snippets  : {len(snippets)}")
    print(f"reference : {reference!r}\n")

    counter = TokenCounter(base["tokenizer"]["name"])
    embedder = Embedder(base)

    for pipeline in ("pipeline_a", "pipeline_b"):
        cfg = load_config(pipeline)
        if args.real:
            cfg["generation"]["backend"] = "mlx"
        chunker = build_chunker(cfg, counter)
        generator = build_generator(cfg)

        chunks = []
        for i, snippet in enumerate(snippets):
            chunks.extend(chunker.chunk(snippet, file_path=f"context_{i}.py"))

        index = InMemoryIndex(embedder)
        index.add(chunks, breadcrumbs=cfg["chunking"]["breadcrumbs"])
        hits = index.search("\n".join(prefix.splitlines()[-30:]), args.k)
        retrieved = [c for c, _ in hits]
        texts = [c.rendered(cfg["chunking"]["breadcrumbs"]) for c in retrieved]

        prompt = build_prompt(retrieved, prefix, cfg["chunking"]["breadcrumbs"])
        generated = generator.generate(prompt)

        stats = summarise(chunks)
        print("=" * 70)
        print(f"{pipeline}")
        print("=" * 70)
        print(f"  chunks           : {stats['n_chunks']}")
        print(f"  tokens mean/med  : {stats['tokens_mean']:.0f} / {stats['tokens_median']:.0f}")
        print(f"  node types       : {stats['node_types']}")
        print(f"  context tokens   : {sum(counter.count(t) for t in texts)}")
        print(f"  retrieval EM     : {retrieval_exact_match(texts, gold)}")
        print(f"  generated        : {generated!r}")
        print(f"  edit similarity  : {edit_similarity(generated, reference):.3f}\n")


if __name__ == "__main__":
    main()
