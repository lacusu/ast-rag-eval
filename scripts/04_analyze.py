#!/usr/bin/env python3
"""Analysis: paired statistics, the token-budget curve, and the results tables.

    python scripts/04_analyze.py

Reads every results/pipeline_*.jsonl, including the .retrieval.jsonl files from
retrieval-only runs. Where both a full and a retrieval-only record exist for the
same key, the full record wins. Retrieval metrics are therefore reported across
the whole k-sweep, and generation metrics only where generation actually ran.

Records with a `budget` field come from the matched-token-budget sweep (D-011,
*.budget*.jsonl). That sweep is the primary comparison: both pipelines get the
same token budget per instance, so the paired tests compare like with like. The
k-sweep tables are secondary (D-005).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import accuracy_per_1k_tokens, edit_similarity_repobench, token_efficiency_ratio
from src.stats import bootstrap_ci, holm, mcnemar, noninferiority, paired_bootstrap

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


def _paired(df, k, column, by="k"):
    a = df[(df.pipeline == "pipeline_a") & (df[by] == k)].dropna(subset=[column]).set_index("instance_id")
    b = df[(df.pipeline == "pipeline_b") & (df[by] == k)].dropna(subset=[column]).set_index("instance_id")
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common]


N_BOOT = 5000
# RQ3 non-inferiority margin on edit similarity (Eq. 2), set by the author on
# 2026-10-14 before any D-014 generation result existed (D-017). About 5% of
# A's ES. One-sided alpha 0.025, Holm across the B@T vs A@2T pairs.
NI_MARGIN_ES = 0.02
NI_ALPHA = 0.025


def fmt_p(p: float, n_resamples: int | None = None) -> str:
    """A bootstrap p of 0 means no resample crossed zero: report it as a bound (D-017)."""
    if n_resamples and p == 0:
        return f"<{1 / n_resamples:.4f}"
    if p < 1e-4:                     # exact tests: rounding would print 0.0000
        return "<0.0001"
    return f"{p:.4f}"


def _binary(a, b, col):
    mc = mcnemar(a[col].tolist(), b[col].tolist())
    boot = paired_bootstrap(a[col].tolist(), b[col].tolist(), n_resamples=N_BOOT)
    return {**boot, "p_value": mc["p_value"], "detail": f"A-only {mc['a_only']}, B-only {mc['b_only']}",
            "boot": False}


def _continuous(a, b, col):
    boot = paired_bootstrap(a[col].tolist(), b[col].tolist(), n_resamples=N_BOOT)
    return {**boot, "detail": "", "boot": True}


# metric -> (test, label). Binary metrics use exact McNemar for p, continuous
# ones the paired bootstrap; both report a bootstrap CI on the mean difference.
METRICS_RET = [("retrieval_em", _binary, "retrieval EM"), ("gold_coverage", _continuous, "gold coverage")]
METRICS_GEN = [("edit_similarity", _continuous, "ES (Eq. 2)"), ("generation_em", _binary, "generation EM"),
               ("es_repobench", _continuous, "ES (RepoBench form)")]


def _family(title, pairs, metrics):
    """Run one family of paired tests per metric, Holm-adjusted across `pairs` (D-012).

    `pairs` is a list of (label, a_frame, b_frame), already aligned on instance.
    """
    print(f"\n### {title}\n")
    for col, test, label in metrics:
        rows = [(lab, len(a), test(a, b, col)) for lab, a, b in pairs
                if col in a.columns and len(a) >= 30
                and a[col].notna().all() and b[col].notna().all()]
        if not rows:
            continue
        adj = holm([r[2]["p_value"] for r in rows])
        print(f"  {label}")
        for (lab, n, r), ph in zip(rows, adj):
            nb = N_BOOT if r["boot"] else None
            print(f"    {lab:<22} n={n:<5} diff(B-A)={r['mean_diff']:+.4f} "
                  f"[{r['ci_low']:+.4f},{r['ci_high']:+.4f}] p={fmt_p(r['p_value'], nb)} "
                  f"p_holm={fmt_p(ph, nb)}  {r['detail']}")


def _noninferiority(pairs, col="edit_similarity", margin=NI_MARGIN_ES,
                    title="RQ3 non-inferiority on ES (Eq. 2)"):
    """RQ3 decision rule (D-017): is B@T non-inferior to A@2T on ES?

    Also used for the within-pipeline control (D-018), X@T against X@2T, with
    the same margin and alpha.
    """
    rows = [(lab, noninferiority(a[col].tolist(), b[col].tolist(), margin, n_resamples=N_BOOT))
            for lab, a, b in pairs
            if len(a) >= 30 and a[col].notna().all() and b[col].notna().all()]
    if not rows:
        return
    adj = holm([r["p_value"] for _, r in rows])
    print(f"\n  {title}: margin {margin}, one-sided alpha {NI_ALPHA}, Holm across pairs")
    for (lab, r), ph in zip(rows, adj):
        verdict = "NON-INFERIOR" if ph < NI_ALPHA else "not shown"
        print(f"    {lab:<22} n={r['n']:<5} diff={r['mean_diff']:+.4f} lower95={r['ci_low']:+.4f} "
              f"vs -{margin}  p={fmt_p(r['p_value'], N_BOOT)} p_holm={fmt_p(ph, N_BOOT)}  {verdict}")


def _align(bdf, a_mask, b_mask):
    a = bdf[a_mask].set_index("instance_id")
    b = bdf[b_mask].set_index("instance_id")
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common]


def budget_section(bdf) -> pd.DataFrame:
    """D-011: the primary comparison, paired at the same token budget.

    Also, per D-017: TER at each budget (proposal Eq. 3, RQ2); the same tests on
    instances where neither pipeline fits its whole pool (saturation); and RQ3's
    reduced-budget comparison, B at budget T against A at 2T.
    """
    has_gen = "edit_similarity" in bdf.columns and bdf.edit_similarity.notna().any()
    bdf = bdf.copy()
    bdf["empty"] = (bdf.n_retrieved == 0).astype(int)
    bdf["fill"] = bdf.context_tokens / bdf.budget
    bdf["saturated"] = (bdf.n_retrieved == bdf.n_chunks).astype(int)
    if has_gen:
        gen = bdf.edit_similarity.notna()
        bdf.loc[gen, "es_repobench"] = [edit_similarity_repobench(g, r) for g, r
                                        in zip(bdf.loc[gen, "generated"], bdf.loc[gen, "reference"])]
    agg = {"n": ("instance_id", "nunique"),
           "context_tokens": ("context_tokens", "mean"),
           "fill": ("fill", "mean"),
           "n_retrieved": ("n_retrieved", "mean"),
           "empty": ("empty", "mean"),
           "saturated": ("saturated", "mean"),
           "retrieval_em": ("retrieval_em", "mean"),
           "gold_coverage": ("gold_coverage", "mean"),
           "gold_full": ("gold_full", "mean")}
    if has_gen:
        agg["edit_similarity"] = ("edit_similarity", "mean")
        agg["generation_em"] = ("generation_em", "mean")
        agg["es_repobench"] = ("es_repobench", "mean")
    summary = bdf.groupby(["pipeline", "budget"]).agg(**agg).reset_index()
    summary["ter_retrieval"] = [token_efficiency_ratio(t, a) for t, a
                                in zip(summary.context_tokens, summary.retrieval_em)]
    summary["ret_per_1k"] = [accuracy_per_1k_tokens(t, a) for t, a
                             in zip(summary.context_tokens, summary.retrieval_em)]
    if has_gen:
        summary["es_per_1k"] = [accuracy_per_1k_tokens(t, a) if pd.notna(a) else float("nan")
                                for t, a in zip(summary.context_tokens, summary.edit_similarity)]

    print("\n### PRIMARY — matched token budget (D-011)\n")
    print("  fill = context_tokens / budget; empty = no chunk fits; saturated = the whole pool fits")
    print("  ter_retrieval = context tokens per unit retrieval EM (proposal Eq. 3; lower is better)\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:9.3f}"))
    summary.to_csv(RESULTS / "summary_budget.csv", index=False)

    metrics = METRICS_RET + (METRICS_GEN if has_gen else [])
    budgets = sorted(bdf.budget.unique())
    is_a, is_b = bdf.pipeline == "pipeline_a", bdf.pipeline == "pipeline_b"

    pairs = [(f"T={t}", *_align(bdf, is_a & (bdf.budget == t), is_b & (bdf.budget == t)))
             for t in budgets]
    _family("Paired tests at matched budget (Holm across budgets)", pairs, metrics)

    # Saturation: where either pipeline fits its whole pool, both see the same
    # code, so these instances can only dilute a difference (D-017).
    unsat = []
    for lab, a, b in pairs:
        keep = (a.saturated == 0) & (b.saturated == 0)
        unsat.append((f"{lab} unsaturated", a[keep], b[keep]))
    _family("Same tests, unsaturated instances only (neither pipeline fits its whole pool)",
            unsat, metrics)

    # RQ3: can B keep A's accuracy on a reduced budget? B at T against A at 2T,
    # same instances. Reported as a CI on B@T - A@2T; whether that is
    # "maintained" depends on a non-inferiority margin the author sets.
    half = [(f"B@{t} vs A@{2 * t}", *_align(bdf, is_a & (bdf.budget == 2 * t), is_b & (bdf.budget == t)))
            for t in budgets if 2 * t in budgets]
    _family("RQ3 — reduced budget: B at T vs A at 2T (diff = B@T - A@2T; Holm across pairs)",
            half, metrics)
    for lab, a, b in half:
        print(f"    {lab:<22} mean context tokens  B {b.context_tokens.mean():7.0f}  "
              f"A {a.context_tokens.mean():7.0f}  (B/A = {b.context_tokens.mean() / a.context_tokens.mean():.2f})")
    if has_gen:
        _noninferiority(half)
        # Control (D-018): does a pipeline keep its own accuracy at half the
        # budget? If A@T passes against A@2T too, a B@T vs A@2T pass reflects
        # accuracy flattening with budget, not something specific to B.
        for name, is_p in (("A", is_a), ("B", is_b)):
            ctrl = [(f"{name}@{t} vs {name}@{2 * t}",
                     *_align(bdf, is_p & (bdf.budget == 2 * t), is_p & (bdf.budget == t)))
                    for t in budgets if 2 * t in budgets]
            _noninferiority(ctrl, title=f"Control, within pipeline {name} "
                                        f"(diff = {name}@T - {name}@2T)")
    return summary


def main() -> None:
    df = load()
    if "gold_coverage" in df.columns:          # D-009; absent from pilot runs
        df["gold_full"] = (df.gold_coverage >= 1.0).astype(int)
    bdf = None
    if "budget" in df.columns:                 # D-011 budget sweep, analysed separately
        bdf = df[df.budget.notna()].astype({"budget": int})
        df = df[df.budget.isna()].astype({"k": int})
    has_gen = "edit_similarity" in df.columns and df.edit_similarity.notna().any()

    print(f"\nloaded {len(df)} records  "
          f"({(df['mode'] == 'full').sum()} full, {(df['mode'] != 'full').sum()} retrieval-only)")

    bsummary = budget_section(bdf) if bdf is not None and len(bdf) else None

    # ---------------- retrieval: the full k-sweep ----------------
    print("\n### SECONDARY — retrieval and token footprint, full k-sweep (matched k, D-005)\n")
    agg = {"n": ("instance_id", "nunique"),
           "context_tokens": ("context_tokens", "mean"),
           "n_chunks": ("n_chunks", "mean"),
           "retrieval_em": ("retrieval_em", "mean")}
    if "gold_coverage" in df.columns:          # D-009; absent from pilot runs
        agg["gold_coverage"] = ("gold_coverage", "mean")
        agg["gold_full"] = ("gold_full", "mean")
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
        boot = paired_bootstrap(a.retrieval_em.tolist(), b.retrieval_em.tolist(), n_resamples=N_BOOT)
        print(f"  k={k:<3} n={len(a):<5} diff(B-A)={boot['mean_diff']:+.4f} "
              f"[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}]  McNemar p={fmt_p(mc['p_value'])} "
              f"(A-only {mc['a_only']}, B-only {mc['b_only']})")

    if "gold_coverage" in df.columns:
        print("\n### Paired tests — gold line coverage (D-009)\n")
        for k in sorted(df.k.unique()):
            a, b = _paired(df, k, "gold_coverage")
            if len(a) < 30:
                print(f"  k={k}: only {len(a)} paired instances - skipping")
                continue
            boot = paired_bootstrap(a.gold_coverage.tolist(), b.gold_coverage.tolist(), n_resamples=N_BOOT)
            mc = mcnemar(a.gold_full.tolist(), b.gold_full.tolist())
            print(f"  k={k:<3} n={len(a):<5} coverage diff(B-A)={boot['mean_diff']:+.4f} "
                  f"[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}] p={fmt_p(boot['p_value'], N_BOOT)}  "
                  f"| fully covered McNemar p={fmt_p(mc['p_value'])}")

    # ---------------- generation, where it ran ----------------
    if has_gen:
        print("\n### Paired tests — generation\n")
        for k in sorted(df.dropna(subset=["edit_similarity"]).k.unique()):
            a, b = _paired(df, k, "edit_similarity")
            if len(a) < 30:
                print(f"  k={k}: only {len(a)} paired instances - skipping")
                continue
            boot = paired_bootstrap(a.edit_similarity.tolist(), b.edit_similarity.tolist(), n_resamples=N_BOOT)
            mc = mcnemar(a.generation_em.tolist(), b.generation_em.tolist())
            print(f"  k={k:<3} n={len(a):<5} ES diff(B-A)={boot['mean_diff']:+.4f} "
                  f"[{boot['ci_low']:+.4f},{boot['ci_high']:+.4f}] p={fmt_p(boot['p_value'], N_BOOT)}  "
                  f"| EM McNemar p={fmt_p(mc['p_value'])}")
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
    if bsummary is not None:
        for (pipeline, label), colour in zip(series, ("C0", "C1")):
            sub = bsummary[bsummary.pipeline == pipeline].sort_values("budget")
            axes[0][0].plot(sub.context_tokens, sub.retrieval_em, marker="s", ls="--",
                            color=colour, alpha=0.7, label=f"{label}, budget sweep")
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
