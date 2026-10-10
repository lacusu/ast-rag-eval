#!/usr/bin/env python3
"""Analysis: paired statistics, the token-budget curve, and the results tables.

    python scripts/04_analyze.py

Reads every results/pipeline_*.jsonl, including the .retrieval.jsonl files from
retrieval-only runs. Where both a full and a retrieval-only record exist for the
same key, the full record wins. Retrieval metrics are therefore reported across
the whole k-sweep, and generation metrics only where generation actually ran.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import accuracy_per_1k_tokens, token_efficiency_ratio
from src.stats import bootstrap_ci, mcnemar, paired_bootstrap

RESULTS = Path("results")


def load() -> pd.DataFrame:
    rows = []
    for path in sorted(RESULTS.glob("pipeline_*.jsonl")):
        with path.open() as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if not rows:
        raise SystemExit("no results found - run scripts/03_run_benchmark.py first")
    df = pd.DataFrame(rows)
    if "mode" not in df:
        df["mode"] = "full"
    df["mode"] = df["mode"].fillna("full")
    # "full" sorts before "retrieval-only", so the full record wins a duplicate key
    df = df.sort_values("mode").drop_duplicates(subset="key", keep="first")
    return df


def _paired(df, k, column):
    a = df[(df.pipeline == "pipeline_a") & (df.k == k)].dropna(subset=[column]).set_index("instance_id")
    b = df[(df.pipeline == "pipeline_b") & (df.k == k)].dropna(subset=[column]).set_index("instance_id")
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common]


def main() -> None:
    df = load()
    has_gen = "edit_similarity" in df.columns and df.edit_similarity.notna().any()

    print(f"\nloaded {len(df)} records  "
          f"({(df['mode'] == 'full').sum()} full, {(df['mode'] != 'full').sum()} retrieval-only)")

    # ---------------- retrieval: the full k-sweep ----------------
    print("\n### Retrieval and token footprint — full k-sweep\n")
    agg = {"n": ("instance_id", "nunique"),
           "context_tokens": ("context_tokens", "mean"),
           "n_chunks": ("n_chunks", "mean"),
           "retrieval_em": ("retrieval_em", "mean")}
    if has_gen:
        agg["edit_similarity"] = ("edit_similarity", "mean")
        agg["generation_em"] = ("generation_em", "mean")

    summary = df.groupby(["pipeline", "k"]).agg(**agg).reset_index()
    summary["ter_retrieval"] = [token_efficiency_ratio(t, a) for t, a
                                in zip(summary.context_tokens, summary.retrieval_em)]
    summary["ret_per_1k"] = [accuracy_per_1k_tokens(t, a) for t, a
                             in zip(summary.context_tokens, summary.retrieval_em)]
    print(summary.to_string(index=False, float_format=lambda x: f"{x:9.3f}"))
    summary.to_csv(RESULTS / "summary.csv", index=False)

    print("\n### Paired tests — retrieval exact match\n")
    for k in sorted(df.k.unique()):
        a, b = _paired(df, k, "retrieval_em")
        if len(a) < 30:
            print(f"  k={k}: only {len(a)} paired instances - skipping")
            continue
        mc = mcnemar(a.retrieval_em.tolist(), b.retrieval_em.tolist())
        boot = paired_bootstrap(a.retrieval_em.tolist(), b.retrieval_em.tolist(), n_resamples=5000)
        print(f"  k={k:<3} n={len(a):<5} diff(B-A)={boot['mean_diff']:+.4f} "
              f"[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}]  McNemar p={mc['p_value']:.4f} "
              f"(A-only {mc['a_only']}, B-only {mc['b_only']})")

    # ---------------- generation, where it ran ----------------
    if has_gen:
        print("\n### Paired tests — generation\n")
        for k in sorted(df.dropna(subset=["edit_similarity"]).k.unique()):
            a, b = _paired(df, k, "edit_similarity")
            if len(a) < 30:
                print(f"  k={k}: only {len(a)} paired instances - skipping")
                continue
            boot = paired_bootstrap(a.edit_similarity.tolist(), b.edit_similarity.tolist())
            mc = mcnemar(a.generation_em.tolist(), b.generation_em.tolist())
            print(f"  k={k:<3} n={len(a):<5} ES diff(B-A)={boot['mean_diff']:+.4f} "
                  f"[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}] p={boot['p_value']:.4f}  "
                  f"| EM McNemar p={mc['p_value']:.4f}")
    else:
        print("\n### Generation\n  not run yet — retrieval-only results so far")

    # ---------------- the headline figure ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib not installed; skipping figure")
        return

    panels = 2 if has_gen else 1
    fig, axes = plt.subplots(1, panels, figsize=(5.8 * panels, 4.3), squeeze=False)
    series = [("pipeline_a", "Baseline (character)"), ("pipeline_b", "Proposed (AST)")]

    for pipeline, label in series:
        sub = summary[summary.pipeline == pipeline].sort_values("context_tokens")
        axes[0][0].plot(sub.context_tokens, sub.retrieval_em, marker="o", label=label)
        for _, r in sub.iterrows():
            axes[0][0].annotate(f"k={int(r.k)}", (r.context_tokens, r.retrieval_em),
                                textcoords="offset points", xytext=(5, -10), fontsize=7)
    axes[0][0].set_xlabel("Mean context tokens per prompt")
    axes[0][0].set_ylabel("Retrieval exact match")
    axes[0][0].set_title("Retrieval accuracy at matched token budget")
    axes[0][0].legend(fontsize=8)
    axes[0][0].grid(alpha=0.3)

    if has_gen:
        for pipeline, label in series:
            sub = (summary[summary.pipeline == pipeline]
                   .dropna(subset=["edit_similarity"]).sort_values("context_tokens"))
            axes[0][1].plot(sub.context_tokens, sub.edit_similarity, marker="o", label=label)
            for _, r in sub.iterrows():
                axes[0][1].annotate(f"k={int(r.k)}", (r.context_tokens, r.edit_similarity),
                                    textcoords="offset points", xytext=(5, -10), fontsize=7)
        axes[0][1].set_xlabel("Mean context tokens per prompt")
        axes[0][1].set_ylabel("Edit similarity")
        axes[0][1].set_title("Completion accuracy at matched token budget")
        axes[0][1].legend(fontsize=8)
        axes[0][1].grid(alpha=0.3)

    fig.tight_layout()
    out = RESULTS / "fig_accuracy_vs_tokens.png"
    fig.savefig(out, dpi=200)
    print(f"\n  saved -> {out}\n  saved -> {RESULTS / 'summary.csv'}")


if __name__ == "__main__":
    main()
