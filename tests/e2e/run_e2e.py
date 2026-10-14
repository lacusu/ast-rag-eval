#!/usr/bin/env python3
"""End-to-end dry run of the real harness, with no model and no network.

    python tests/e2e/run_e2e.py --n 60

Installs substitutes for the heavy dependencies (tests/e2e/fakes.py) into
sys.modules, then drives `src.runner.run()` itself - the same function the real
benchmark calls. It exercises both modes, checks that resume works, and writes
the same artifacts the real run produces so their shape can be reviewed early.

THE NUMBERS IT PRODUCES ARE NOT RESULTS. The embedder is a hash function and the
model is a scripted stub. Output goes to validation/, never results/.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from tests.e2e.fakes import install_all          # noqa: E402

install_all()                                    # MUST precede any src import

import pandas as pd                              # noqa: E402

from tests.e2e.corpus import (build_instances,   # noqa: E402
                              build_large_instances)

_INSTANCES: list[dict] = []


def _install_datasets():
    mod = types.ModuleType("datasets")

    class _DS(list):
        def shuffle(self, seed=0):
            return self

        def select(self, idx):
            return _DS([self[i] for i in idx])

        @property
        def features(self):
            return list(self[0].keys()) if self else []

    mod.load_dataset = lambda name, split=None, **kw: _DS(_INSTANCES)
    sys.modules["datasets"] = mod


_install_datasets()

from src.chunkers import build_chunker            # noqa: E402
from src.chunkstats import summarise              # noqa: E402
from src.config import load_config                # noqa: E402
from src.metrics import (accuracy_per_1k_tokens,  # noqa: E402
                         token_efficiency_ratio)
from src.runner import results_path, run          # noqa: E402
from src.stats import mcnemar, paired_bootstrap   # noqa: E402
from src.tokens import TokenCounter               # noqa: E402

OUT = ROOT / "validation"
GEN_K = [1, 5, 20]          # the narrowed generation sweep
GEN_BUDGETS = [1000, 2000, 4000]   # D-011 generation budgets


def _cfg(pipeline):
    cfg = load_config(pipeline)
    cfg["run"]["results_dir"] = str(OUT)
    cfg["generation"]["backend"] = "mlx"          # the faked one, with early stop
    return cfg


def _count(path):
    return sum(1 for _ in path.open()) if path.exists() else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--corpus", choices=["small", "large", "mixed"], default="large")
    args = ap.parse_args()

    global _INSTANCES
    if args.corpus == "small":
        _INSTANCES = build_instances(args.n)
    elif args.corpus == "large":
        _INSTANCES = build_large_instances(args.n)
    else:
        half = args.n // 2
        _INSTANCES = build_instances(half) + build_large_instances(args.n - half)

    OUT.mkdir(exist_ok=True)
    # Truncate rather than unlink: deleting is blocked in some sandboxed
    # environments, and an empty file gives the same clean slate.
    for f in OUT.glob("pipeline_*.jsonl"):
        try:
            f.write_text("")
        except OSError as exc:
            print(f"    warning: could not clear {f.name} ({exc})")

    base = load_config()
    counter = TokenCounter(base["tokenizer"]["name"])
    all_k = base["retrieval"]["k_values"]

    print("=" * 78)
    print(f"END-TO-END DRY RUN  |  {args.n} instances ({args.corpus})")
    print(f"  retrieval sweep k = {all_k}   generation sweep k = {GEN_K}")
    print("=" * 78)

    # ---- phase 1: retrieval-only, full k-sweep, no LLM -----------------
    print("\n[1] retrieval-only, full k-sweep (no LLM)")
    for pipeline in ("pipeline_a", "pipeline_b"):
        path = run(_cfg(pipeline), retrieval_only=True)
        print(f"    {pipeline}: {_count(path)} records -> {path.name}")

    # ---- phase 2: generation, narrowed k-sweep -------------------------
    print(f"\n[2] generation, k = {GEN_K}")
    for pipeline in ("pipeline_a", "pipeline_b"):
        path = run(_cfg(pipeline), retrieval_only=False, k_values=GEN_K)
        print(f"    {pipeline}: {_count(path)} records -> {path.name}")

    # ---- phase 3: resume must be a no-op -------------------------------
    print("\n[3] resume check — re-running must add nothing")
    ok = True
    for pipeline in ("pipeline_a", "pipeline_b"):
        for ro, ks in ((True, None), (False, GEN_K)):
            p = results_path(_cfg(pipeline), ro)
            before = _count(p)
            run(_cfg(pipeline), retrieval_only=ro, k_values=ks)
            after = _count(p)
            tag = "retrieval" if ro else "full     "
            status = "OK" if before == after else "BROKEN"
            if before != after:
                ok = False
            print(f"    {pipeline} {tag}: {before} -> {after}  [{status}]")
    if not ok:
        raise SystemExit("resume is broken — a long run would duplicate work")

    # ---- phase 3b: matched token budget sweep (D-011) ------------------
    budgets = base["retrieval"]["budgets"]
    print(f"\n[3b] budget sweep (D-011): retrieval {budgets}, generation {GEN_BUDGETS}")
    for pipeline in ("pipeline_a", "pipeline_b"):
        for ro, bs in ((True, budgets), (False, GEN_BUDGETS)):
            path = run(_cfg(pipeline), retrieval_only=ro, budgets=bs)
            before = _count(path)
            run(_cfg(pipeline), retrieval_only=ro, budgets=bs)
            if _count(path) != before:
                raise SystemExit(f"budget resume is broken: {path.name}")
            recs = [json.loads(l) for l in path.open() if l.strip()]
            over = [r for r in recs if r["context_tokens"] > r["budget"]]
            if over:
                raise SystemExit(f"{len(over)} records exceed their budget in {path.name}")
            print(f"    {pipeline} {'retrieval' if ro else 'full     '}: {len(recs)} records, "
                  f"0 over budget, resume OK -> {path.name}")
        # A budget record that took m chunks must equal the k-sweep record at k = m.
        krecs = {(r["instance_id"], r["k"]): r for r in
                 map(json.loads, results_path(_cfg(pipeline), True).open())}
        brecs = map(json.loads, results_path(_cfg(pipeline), True, budget=True).open())
        checked = 0
        for r in brecs:
            kr = krecs.get((r["instance_id"], r["n_retrieved"]))
            if kr is None:
                continue
            checked += 1
            if (kr["context_tokens"], kr["retrieval_em"]) != (r["context_tokens"], r["retrieval_em"]):
                raise SystemExit(f"budget and k-sweep disagree on {r['key']}")
        print(f"    {pipeline}: budget records agree with k-sweep on {checked} shared prefixes")

    # ---- chunk statistics ---------------------------------------------
    print("\n[4] chunk statistics")
    chunk_report = {}
    for pipeline in ("pipeline_a", "pipeline_b"):
        cfg = _cfg(pipeline)
        chunker = build_chunker(cfg, counter)
        chunks = []
        for row in _INSTANCES:
            for i, sn in enumerate(c["snippet"] for c in row["context"]):
                chunks.extend(chunker.chunk(sn, file_path=f"context_{i}.py"))
        st = summarise(chunks)
        chunk_report[pipeline] = st
        print(f"    {pipeline}: {st['n_chunks']} chunks  "
              f"mean {st['tokens_mean']:.0f} tk  "
              f"syntactic validity {st['syntax_validity_rate']:.1%}")

    # ---- analysis ------------------------------------------------------
    rows = []
    for p in sorted(OUT.glob("pipeline_*.jsonl")):
        rows += [json.loads(l) for l in p.open() if l.strip()]
    df = pd.DataFrame(rows)
    if "budget" in df.columns:          # budget sweep was checked in [3b]
        df = df[df.budget.isna()].astype({"k": int})
    df["mode"] = df["mode"].fillna("full")
    df = df.sort_values("mode").drop_duplicates(subset="key", keep="first")

    summary = (df.groupby(["pipeline", "k"])
                 .agg(n=("instance_id", "nunique"),
                      context_tokens=("context_tokens", "mean"),
                      retrieval_em=("retrieval_em", "mean"),
                      edit_similarity=("edit_similarity", "mean"))
                 .reset_index())
    summary["ret_per_1k"] = [accuracy_per_1k_tokens(t, a) for t, a
                             in zip(summary.context_tokens, summary.retrieval_em)]
    print("\n[5] summary — the shape the real results take\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:9.3f}", na_rep="   —"))

    print("\n[6] paired tests — retrieval exact match\n")
    for k in sorted(df.k.unique()):
        a = df[(df.pipeline == "pipeline_a") & (df.k == k)].set_index("instance_id")
        b = df[(df.pipeline == "pipeline_b") & (df.k == k)].set_index("instance_id")
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
        mc = mcnemar(a.retrieval_em.tolist(), b.retrieval_em.tolist())
        boot = paired_bootstrap(a.retrieval_em.tolist(), b.retrieval_em.tolist(), n_resamples=2000)
        print(f"    k={k:<3} n={len(common):<4} diff(B-A)={boot['mean_diff']:+.4f} "
              f"[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}]  McNemar p={mc['p_value']:.4f}")

    # ---- what the split saves -----------------------------------------
    n_full = int((df["mode"] == "full").sum())
    n_ret = int((df["mode"] != "full").sum())
    naive = len(_INSTANCES) * 2 * len(all_k)
    print("\n[7] cost of the retrieval/generation split\n")
    print(f"    naive design  : {naive} LLM calls (every instance × pipeline × k)")
    print(f"    this design   : {n_full} LLM calls + {n_ret} retrieval-only records")
    print(f"    LLM calls cut : {100 * (1 - n_full / naive):.0f}%")

    (OUT / "dryrun_chunkstats.json").write_text(json.dumps(chunk_report, indent=2))
    summary.to_csv(OUT / "dryrun_summary.csv", index=False)
    print(f"\nartifacts -> {OUT}/")


if __name__ == "__main__":
    main()
