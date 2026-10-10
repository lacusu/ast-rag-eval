#!/usr/bin/env python3
"""Measure real local inference throughput. Fills D-003 in DECISIONS.md.

Every schedule estimate downstream depends on this number, so measure it rather
than assuming it.

    python scripts/01_measure_throughput.py --n 20
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.generate import build_generator
from src.tokens import TokenCounter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--prompt-tokens", type=int, default=3000)
    args = ap.parse_args()

    cfg = load_config()
    cfg["generation"]["backend"] = "mlx"
    counter = TokenCounter(cfg["tokenizer"]["name"])
    gen = build_generator(cfg)

    filler = ("def helper_function(value):\n"
              "    result = value * 2\n"
              "    return result\n\n")
    body = filler * (args.prompt_tokens // counter.count(filler) + 1)
    prompt = counter.truncate(body, args.prompt_tokens)
    prompt_tokens = counter.count(prompt)

    print(f"warming up ...")
    gen.generate(prompt)

    times = []
    for i in range(args.n):
        t0 = time.perf_counter()
        gen.generate(prompt)
        dt = time.perf_counter() - t0
        times.append(dt)
        print(f"  {i+1:>3}/{args.n}  {dt:6.2f}s")

    mean = statistics.mean(times)
    k_count = len(cfg["retrieval"]["k_values"])
    n_inst = cfg["dataset"]["sample_size"]
    total_runs = n_inst * 2 * k_count
    hours = total_runs * mean / 3600

    print("\n" + "=" * 70)
    print(f"prompt tokens          : {prompt_tokens}")
    print(f"mean seconds/instance  : {mean:.2f}  (median {statistics.median(times):.2f})")
    print(f"approx prefill tok/s   : {prompt_tokens / mean:.0f}  (upper bound)")
    print(f"\nFULL SWEEP PROJECTION")
    print(f"  {n_inst} instances x 2 pipelines x {k_count} k-values = {total_runs:,} runs")
    print(f"  estimated wall-clock : {hours:.1f} hours  ({hours/24:.1f} days)")
    print("=" * 70)
    print("\nWrite these numbers into DECISIONS.md D-003.")
    print("If the projection exceeds ~60 hours, cut k_values in configs/base.yaml")
    print("or reduce dataset.sample_size. That is a one-line change by design.")


if __name__ == "__main__":
    main()
