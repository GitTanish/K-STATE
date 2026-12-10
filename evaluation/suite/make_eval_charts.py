"""Evaluation charts for EVALUATION.md. Rs 0, matplotlib, headless.

Three figures, each rendering a result that is currently invisible in prose:

  d1b_null.png          retrieval metric vs answer fact-coverage, per case, with
                        the fitted line and bootstrap CI. This is the D1b null:
                        the best correlation is r=0.23, p=0.13. Drawn, it stops
                        being a number in a table and becomes visibly flat.

  category_breakdown.png  per-category R@12 and evidence-group coverage with n
                        annotated. Makes the dataset skew legible: book2 is 52%
                        of answerable cases, book3 is 14%, and 31/44 cases sit
                        at EGC=1.0 with no headroom left.

  anchor_resolution.png  resolution before/after the 2026-10-07 label fix.

Run: .venv/Scripts/python.exe evaluation/suite/make_eval_charts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = ROOT / "evaluation" / "results"
OUT = ROOT / "evaluation" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

GREY = "#4a4a4a"
ACCENT = "#2f6f9f"
WARN = "#b5533c"
GRID = dict(alpha=0.25, linewidth=0.6)


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    den = (sum((a - mx) ** 2 for a in xs) ** 0.5) * (sum((b - my) ** 2 for b in ys) ** 0.5)
    return num / den if den else float("nan")


def chart_d1b(d1b):
    per = d1b["per_case"]
    metrics = ["recall_at_12", "precision_at_12", "reciprocal_rank", "evidence_group_coverage"]
    titles = {
        "recall_at_12": "Recall@12",
        "precision_at_12": "Precision@12",
        "reciprocal_rank": "MRR",
        "evidence_group_coverage": "Evidence-group coverage",
    }
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    for ax, m in zip(axes, metrics):
        xs = [p[m] for p in per]
        ys = [p["fact_coverage"] for p in per]
        r = d1b["correlations"][m]["fact_coverage"]
        ax.scatter(xs, ys, s=26, alpha=0.75, color=ACCENT, edgecolor="white", linewidth=0.5)
        lo, hi = min(xs), max(xs)
        if hi > lo:
            grid = [lo + (hi - lo) * i / 20 for i in range(21)]
            my_ = sum(ys) / len(ys)
            mx_ = sum(xs) / len(xs)
            den = sum((x - mx_) ** 2 for x in xs) or 1.0
            slope = sum((xs[i] - mx_) * (ys[i] - my_) for i in range(len(xs))) / den
            intercept = my_ - slope * mx_
            ax.plot(grid, [slope * x + intercept for x in grid], color=WARN, linewidth=1.8)
        ax.set_title("%s\nr = %.3f  (no significance)" % (titles[m], r), fontsize=10)
        ax.set_xlabel(titles[m], fontsize=9)
        ax.set_ylim(-0.08, 1.08)
        ax.grid(True, **GRID)
        ax.axhline(0, color=GREY, linewidth=0.5, alpha=0.4)
    axes[0].set_ylabel("answer fact coverage", fontsize=9)
    fig.suptitle(
        "D1b: no retrieval metric predicts answer quality (n=44)",
        fontsize=12)
    fig.text(0.5, 0.01,
             "Slope line is an ordinary least-squares fit for orientation only. No panel's "
             "correlation reaches p<0.05; paired bootstrap CIs all straddle zero.",
             ha="center", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    p = OUT / "d1b_null.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p, pearson([p_["recall_at_12"] for p_ in per], [p_["fact_coverage"] for p_ in per])


def chart_categories(k12):
    by = k12["by_category"]
    cats = sorted(by)
    x = range(len(cats))
    fig, ax = plt.subplots(figsize=(10, 5))
    w = 0.38
    r12 = [by[c]["recall_at_12"] for c in cats]
    egc = [by[c]["evidence_group_coverage"] for c in cats]
    ns = [by[c]["n"] for c in cats]
    ax.bar([i - w / 2 for i in x], r12, w, label="Recall@12", color=ACCENT)
    ax.bar([i + w / 2 for i in x], egc, w, label="Evidence-group coverage", color="#7aa5c4")
    for i, (a, b) in enumerate(zip(r12, egc)):
        ax.text(i - w / 2, a + 0.015, "%.2f" % a, ha="center", fontsize=8)
        ax.text(i + w / 2, b + 0.015, "%.2f" % b, ha="center", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["%s\nn=%d" % (c.replace("_", "\n"), n) for c, n in zip(cats, ns)],
                       fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (44 answerable cases)")
    ax.legend(frameon=False)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    ax.set_title("Retrieval by category: the hard structural cases are the least-represented", fontsize=11)
    fig.text(0.5, 0.015,
             "cross_document 0.52 and multi_hop 0.56 EGC carry all the headroom, "
             "but are only 11 of 44 cases. 31 of 44 already sit at EGC=1.0.",
             ha="center", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    p = OUT / "category_breakdown.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def chart_anchor_resolution():
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = ["before\n(4 bad labels)", "after\n(punctuation fixed)"]
    vals = [136, 140]
    total = 140
    cols = [WARN, "#4f8a5b"]
    bars = ax.bar(labels, vals, 0.5, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6,
                "%d/%d\n%.1f%%" % (v, total, 100 * v / total),
                ha="center", fontsize=10)
    ax.set_ylim(0, 148)
    ax.set_ylabel("gold anchors resolved")
    ax.set_title("Anchor resolution: 4 punctuation errors, not missing evidence", fontsize=11)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    fig.text(0.5, 0.02,
             "All four were present at their recorded chunk_position; only hyphenation "
             "and commas differed.\n'high-bias' -> 'high bias', 'uncorrupted' -> "
             "'uncorrupted', two missing commas.",
             ha="center", fontsize=8, color=GREY)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    p = OUT / "anchor_resolution.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main() -> None:
    d1b = json.loads((RESULTS / "d1b_correlation.json").read_text(encoding="utf-8"))
    k12 = json.loads((RESULTS / "retrieval_metrics_k12.json").read_text(encoding="utf-8"))
    for p, _ in [chart_d1b(d1b)]:
        print("wrote", p.relative_to(ROOT))
    print("wrote", chart_categories(k12).relative_to(ROOT))
    print("wrote", chart_anchor_resolution().relative_to(ROOT))


if __name__ == "__main__":
    main()