#!/usr/bin/env python3
"""Run the benchmark for one pipeline. Resumable - safe to re-run.

Recommended order, because retrieval costs about an hour and generation a day:

    # 1. Retrieval only, no LLM (RQ1, RQ2). ~1 h per command.
    python scripts/03_run_benchmark.py --pipeline pipeline_a --retrieval-only            # k-sweep, secondary
    python scripts/03_run_benchmark.py --pipeline pipeline_a --retrieval-only --budgets  # budgets, primary (D-011)
    #    ... and the same two for pipeline_b

    # 2. Generation at matched budget (RQ3). ~16-17 h per pipeline.
    caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_a --budgets 1000,2000,4000
    caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_b --budgets 1000,2000,4000

A bare --budgets uses retrieval.budgets from configs/base.yaml. Budget runs write
*.budget[.retrieval].jsonl; k runs write *[.retrieval].jsonl. Runs are offline by
default and log provenance to results/manifest.jsonl (D-015).

`caffeinate -dims` stops the Mac sleeping mid-run. Both modes checkpoint after
every record, so an interrupted run resumes instead of restarting.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# D-015: offline by default, so a Hub update cannot change the model, tokenizer,
# embedder code or dataset part-way through a multi-day run. Everything is in
# the local cache after the first download. Pass --online to fetch.
if "--online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import manifest
from src.config import load_config
from src.runner import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True, choices=["pipeline_a", "pipeline_b"])
    ap.add_argument("--limit", type=int, default=None, help="override sample size")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="skip the LLM entirely; answers RQ1 and RQ2 in minutes")
    ap.add_argument("--k", type=str, default=None,
                    help="comma-separated k values, overriding configs/base.yaml")
    ap.add_argument("--budgets", nargs="?", const="config", default=None,
                    help="run the token-budget sweep (D-011) instead of the k-sweep; "
                         "comma-separated, or bare to use configs/base.yaml")
    ap.add_argument("--stub", action="store_true", help="dry run without the model")
    ap.add_argument("--online", action="store_true",
                    help="allow Hugging Face downloads (default: offline, D-015)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.pipeline)
    if args.stub:
        cfg["generation"]["backend"] = "stub"

    ks = [int(x) for x in args.k.split(",")] if args.k else None
    budgets = None
    if args.budgets == "config":
        budgets = cfg["retrieval"]["budgets"]
    elif args.budgets:
        budgets = [int(x) for x in args.budgets.split(",")]
    if budgets is not None and ks is not None:
        ap.error("--k and --budgets are separate sweeps; pass one")
    log_path = manifest.append(cfg, sys.argv)
    logging.info("provenance -> %s", log_path)
    out = run(cfg, limit=args.limit, retrieval_only=args.retrieval_only,
              k_values=ks, budgets=budgets)
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
