"""Figures: PQ, PC, F1* and F1 against the fraction of comparisons.

Single-pass methods: one point per LSH threshold, averaged over bootstraps.
Multi-pass: its 2-D grid of settings is shown as faint dots; the line follows
the settings chosen on TRAINING data for each budget (see ``analysis``), so it
is not an envelope picked on the test data.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .analysis import budget_path, load  # noqa: E402

# Categorical slots in fixed order (reference palette, light mode). Markers and
# line styles double-encode identity for greyscale print.
STYLE = {
    "concat":       dict(color="#257de0", marker="D", ls="-",  label="Combined single pass (A+B), main"),
    "title_qgrams": dict(color="#f47230", marker="s", ls="--", label="Pass A: title q-grams"),
    "attributes":   dict(color="#00b894", marker="^", ls="--", label="Pass B: attributes"),
    "multipass":    dict(color="#f2a600", marker="o", ls=":",  label="Multi-pass (A ∪ B)"),
    "model_words":  dict(color="#ee7fac", marker="v", ls="-.", label="Baseline: MSMP+ as published"),
    # same hue as its sibling baseline; marker and line style tell them apart
    "model_words_strong": dict(color="#ee7fac", marker="^", ls=":", label="Baseline: MSMP+, our cleaning"),
    "multipass_routed": dict(color="#008a17", marker="P", ls="-", label="Multi-pass, B routed"),
    "multipass_and":    dict(color="#6a4ce2", marker="X", ls="-", label="Multi-pass, A AND B"),
    "crossband":        dict(color="#ec4647", marker="*", ls="-", label="Cross-view bands"),
}
MULTIPASS_METHODS = ("multipass", "multipass_routed", "multipass_and", "crossband")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
METRICS = [("PQ", "Pair quality"), ("PC", "Pair completeness"),
           ("F1_star", "F1*"), ("F1", "F1 (after matcher)")]
LOG_XMIN = 1e-4


def _aggregate(rows: List[Dict]) -> Dict[str, List[Dict]]:
    """Mean of every metric per setting (method, t_a, t_b) over bootstraps."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r.get("setting"))].append(r)
    boots = {r["bootstrap"] for r in rows}
    out = defaultdict(list)
    for (method, setting), rs in groups.items():
        point = {"setting": setting}
        for key in ("fraction", "PQ", "PC", "F1_star", "F1"):
            have = [r for r in rs if r.get(key) is not None]
            # only where every bootstrap has a value, so means are comparable;
            # several hash seeds of one bootstrap are averaged first
            if {r["bootstrap"] for r in have} != boots:
                point[key] = None
                continue
            by_boot = defaultdict(list)
            for r in have:
                by_boot[r["bootstrap"]].append(r[key])
            point[key] = sum(sum(v) / len(v) for v in by_boot.values()) / len(by_boot)
        out[method].append(point)
    for pts in out.values():
        pts.sort(key=lambda p: p["fraction"])
    return out


def _style_axes(ax, ylabel: str, xmax: Optional[float], logx: bool) -> None:
    ax.set_xlabel("Fraction of comparisons" + (" (log scale)" if logx else ""), color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(LOG_XMIN, xmax or 1)
    else:
        ax.set_xlim(0, xmax)
    ax.set_ylim(bottom=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT2)
    ax.tick_params(colors=TEXT2)


def _draw(ax, rows: List[Dict], agg: Dict[str, List[Dict]], metric: str, ylabel: str,
          xmax: Optional[float], logx: bool) -> None:
    for method, style in STYLE.items():
        if method not in agg:
            continue
        if method in MULTIPASS_METHODS:
            grid = [p for p in agg[method] if p[metric] is not None]
            ax.scatter([p["fraction"] for p in grid], [p[metric] for p in grid],
                       s=8, color=style["color"], alpha=0.15, linewidths=0)
            pts = budget_path(rows, method)
        else:
            pts = agg[method]
        pts = [p for p in pts if p[metric] is not None and (not logx or p["fraction"] > 0)]
        if not pts:
            continue
        ax.plot([p["fraction"] for p in pts], [p[metric] for p in pts], color=style["color"],
                ls=style["ls"], lw=2, marker=style["marker"], ms=5, label=style["label"])
    if metric == "F1" and agg.get("all_pairs") and agg["all_pairs"][0]["F1"] is not None:
        ref = agg["all_pairs"][0]
        ax.axhline(ref["F1"], color=TEXT2, lw=1, ls=(0, (4, 3)))
        ax.text(0.98, 0.04, f"dashed: all pairs, no LSH (F1 = {ref['F1']:.3f})",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT2)
    _style_axes(ax, ylabel, xmax, logx)


def plot_results(results: Path, outdir: Path, xmax: Optional[float] = None,
                 logx: bool = False) -> List[Path]:
    rows = load(results)
    agg = _aggregate(rows)
    outdir.mkdir(parents=True, exist_ok=True)
    has_f1 = any(p["F1"] is not None for pts in agg.values() for p in pts)
    metrics = [m for m in METRICS if has_f1 or m[0] != "F1"]  # F1 needs the matcher
    suffix = "_log" if logx else ""
    written = []
    for metric, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(5, 4.6))
        _draw(ax, rows, agg, metric, ylabel, xmax, logx)
        # below the plot area, so it never covers a curve
        ax.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="upper center",
                  bbox_to_anchor=(0.5, -0.2), ncol=2)
        fig.tight_layout()
        path = outdir / f"{metric.lower()}{suffix}.pdf"
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"), dpi=160)
        plt.close(fig)
        written.append(path)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    if not has_f1:
        axes.flat[3].remove()
    for ax, (metric, ylabel) in zip(axes.flat, metrics):
        _draw(ax, rows, agg, metric, ylabel, xmax, logx)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = outdir / f"overview{suffix}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    written.append(path)
    return written
