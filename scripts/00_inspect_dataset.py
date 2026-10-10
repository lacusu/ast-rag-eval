#!/usr/bin/env python3
"""THE FIRST SCRIPT TO RUN. Resolves D-002 in DECISIONS.md.

Prints the structure of RepoBench instances so you can answer, with evidence,
whether `context` is a supplied candidate pool or raw cross-file source text.
Nothing else in the project is worth building until that question is settled.

    python scripts/00_inspect_dataset.py --n 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data import context_snippets, load_instances


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config()
    ds = load_instances(cfg, limit=args.n)

    print("=" * 78)
    print(f"DATASET : {cfg['dataset']['name']}  split={cfg['dataset']['split']}")
    print(f"FEATURES: {list(ds.features)}")
    print("=" * 78)

    for i, row in enumerate(ds):
        snippets = context_snippets(row)
        lens = [len(s) for s in snippets]
        print(f"\n--- instance {i} " + "-" * 60)
        print(f"repo          : {row.get('repo_name')}")
        print(f"file          : {row.get('file_path')}")
        print(f"level         : {row.get('level')}   token_num={row.get('token_num')}")
        print(f"context type  : {type(row.get('context')).__name__}")
        print(f"n snippets    : {len(snippets)}")
        print(f"snippet chars : min={min(lens) if lens else 0} "
              f"max={max(lens) if lens else 0} "
              f"mean={sum(lens)//len(lens) if lens else 0}")
        print(f"gold index    : {row.get('gold_snippet_index')}")
        print(f"next_line     : {(row.get('next_line') or '')[:90]}")
        if snippets:
            print("--- first snippet, first 25 lines ---")
            for line in snippets[0].splitlines()[:25]:
                print("   |", line)

    print("\n" + "=" * 78)
    print("""NOW ANSWER THIS, IN DECISIONS.md UNDER D-002:

  Are the snippets above already whole functions/classes (a retrieved candidate
  pool), or are they raw file text that still needs chunking?

  * Already function/class shaped  -> Option 1 understates the AST effect.
    Either go to Option 2 (clone repos), or reframe the thesis explicitly as
    "re-chunking a retrieved pool" and say so in the Methodology. Both are
    defensible; silently doing Option 1 while claiming repository-level
    chunking is not.
  * Raw multi-line file text       -> Option 1 is fine. Record that and move on.

  Write the answer, the evidence (instance numbers, snippet shapes), and the
  consequence. That paragraph is your Methodology section 3.2.""")
    print("=" * 78)


if __name__ == "__main__":
    main()
