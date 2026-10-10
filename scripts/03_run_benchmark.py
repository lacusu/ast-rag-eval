#!/usr/bin/env python3
"""Run the benchmark for one pipeline. Resumable - safe to re-run.

Recommended order, because retrieval costs minutes and generation costs hours:

    # 1. Full k-sweep, retrieval metrics only. ~minutes. Answers RQ1 and RQ2.
    python scripts/03_run_benchmark.py --pipeline pipeline_a --retrieval-only
    python scripts/03_run_benchmark.py --pipeline pipeline_b --retrieval-only

    # 2. Generation, on whatever k-sweep the throughput measurement allows.
    caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_a --k 1,5,20
    caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_b --k 1,5,20

`caffeinate -dims` stops the Mac sleeping mid-run. Both modes checkpoint after
every record, so an interrupted run resumes instead of restarting.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
    ap.add_argument("--stub", action="store_true", help="dry run without the model")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.pipeline)
    if args.stub:
        cfg["generation"]["backend"] = "stub"

    ks = [int(x) for x in args.k.split(",")] if args.k else None
    out = run(cfg, limit=args.limit, retrieval_only=args.retrieval_only, k_values=ks)
    print(f"\nresults -> {out}")


if __name__ == "__main__":
    main()
