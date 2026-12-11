"""Turning the results CSV into budget tables and paired comparisons.

Everything here uses the settings chosen on TRAINING data for each budget
(column ``selected_budgets``), so a method with more settings to choose from
gains no advantage from picking its best setting on the test data.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats

METRICS = ("fraction", "PQ", "PC", "F1_star", "F1", "scored_pairs")
TIMES = ("lsh_seconds", "filter_seconds", "match_seconds", "total_seconds")
NUMERIC_EXCLUDE = {"method", "selected_budgets", "filters", "setting"}


def load(path: Path) -> List[Dict]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in NUMERIC_EXCLUDE:
                r[k] = float(v) if v not in ("", None) else None
        r["selected_budgets"] = [float(x) for x in (r.get("selected_budgets") or "").split(";") if x]
    return rows


def budgets_in(rows: Sequence[Dict]) -> List[float]:
    return sorted({b for r in rows for b in r["selected_budgets"]})


def selected(rows: Sequence[Dict], method: str, budget: float) -> Dict[float, Dict]:
    """Bootstrap -> test results of the setting chosen on training data for this budget.

    With several hash seeds per bootstrap, a setting is chosen per seed and the
    numeric results are averaged over the seeds (each metric over the seeds
    that have it: F1 exists only where the matcher ran).
    """
    per_boot: Dict[float, List[Dict]] = defaultdict(list)
    for r in rows:
        if r["method"] == method and budget in r["selected_budgets"]:
            per_boot[r["bootstrap"]].append(r)
    out = {}
    for boot, rs in per_boot.items():
        if len(rs) == 1:
            out[boot] = rs[0]
            continue
        avg: Dict = {"method": method, "bootstrap": boot, "hash_seeds_averaged": len(rs)}
        for k in rs[0]:
            if k in NUMERIC_EXCLUDE or k in ("bootstrap", "hash_seed"):
                continue
            vals = [r[k] for r in rs if isinstance(r.get(k), (int, float))]
            avg[k] = float(np.mean(vals)) if vals else None
        out[boot] = avg
    return out


def budget_path(rows: Sequence[Dict], method: str, filter_key: Optional[str] = None) -> List[Dict]:
    """Mean test metrics of the training-selected setting, per budget.

    A budget is reported only when every bootstrap has a selected setting, and
    F1 only when the matcher ran on all of them, so the means are comparable.
    """
    n_boot = len({r["bootstrap"] for r in rows})
    out = []
    for budget in budgets_in(rows):
        sel = selected(rows, method, budget)
        if len(sel) < n_boot:
            continue
        point = {"budget": budget, "n": len(sel)}
        for m in METRICS:
            vals = [r[m] for r in sel.values() if r.get(m) is not None]
            point[m] = float(np.mean(vals)) if len(vals) == n_boot else None
            point[m + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) == n_boot and n_boot > 1 else None
        out.append(point)
    return out


def paired_comparison(rows: Sequence[Dict], method: str, other: str, metric: str,
                      budget: float) -> Optional[Dict]:
    """Paired differences ``method - other`` over bootstraps at one budget.

    Returns the mean difference, a 95% t-interval and a two-sided Wilcoxon
    signed-rank p-value (zero differences split between the signs).
    """
    a, b = selected(rows, method, budget), selected(rows, other, budget)
    common = sorted(k for k in a if k in b and a[k].get(metric) is not None and b[k].get(metric) is not None)
    if len(common) < 3:
        return None
    diffs = np.array([a[k][metric] - b[k][metric] for k in common])
    mean, sd, n = diffs.mean(), diffs.std(ddof=1), len(diffs)
    half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if sd > 0 else 0.0
    p = 1.0 if np.all(diffs == 0) else float(stats.wilcoxon(diffs, zero_method="zsplit").pvalue)
    return {"method": method, "other": other, "metric": metric, "budget": budget, "n": n,
            "mean_diff": float(mean), "ci_low": float(mean - half), "ci_high": float(mean + half),
            "wins": int((diffs > 0).sum()), "losses": int((diffs < 0).sum()), "p_wilcoxon": p}


def _fmt(x: Optional[float], digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def report(rows: Sequence[Dict], budgets: Sequence[float] = (0.005, 0.01, 0.02, 0.05, 0.1),
           reference: str = "concat") -> str:
    """Markdown report: budget tables per metric and paired comparisons."""
    methods = [m for m in ("model_words", "model_words_strong", "title_qgrams", "attributes", "concat", "multipass",
                           "multipass_routed", "multipass_and", "crossband")
               if any(r["method"] == m for r in rows)]
    n_boot = len({r["bootstrap"] for r in rows})
    lines = [f"# Results ({n_boot} bootstraps)", "",
             "Settings chosen on training data for each budget (fraction of comparisons); "
             "test results averaged over bootstraps (± standard deviation).", ""]
    paths = {m: {p["budget"]: p for p in budget_path(rows, m)} for m in methods}
    for metric, label in (("PC", "Pair completeness"), ("PQ", "Pair quality"),
                          ("F1_star", "F1*"), ("F1", "F1 after the matcher"),
                          ("fraction", "Test fraction of comparisons actually used")):
        lines += [f"## {label}", "", "| Method | " + " | ".join(f"≤ {b:g}" for b in budgets) + " |",
                  "|---|" + "---|" * len(budgets)]
        for m in methods:
            cells = []
            for b in budgets:
                p = paths[m].get(b)
                v = p.get(metric) if p else None
                sd = p.get(metric + "_sd") if p else None
                cells.append(_fmt(v, 4 if metric == "fraction" else 3) +
                             (f" ± {_fmt(sd, 3)}" if sd is not None and metric != "fraction" else ""))
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")

    ref_rows = [r for r in rows if r["method"] == "all_pairs" and r.get("F1") is not None]
    if ref_rows:
        f1 = [r["F1"] for r in ref_rows]
        lines += [f"Reference without LSH (all pairs, filters applied): F1 = {np.mean(f1):.3f} "
                  f"± {np.std(f1, ddof=1) if len(f1) > 1 else 0:.3f}", ""]
        lines += timing_table(rows, methods, ref_rows, budgets)

    if reference in methods:
        lines += [f"## Paired comparison: {reference} minus each method", "",
                  "Mean difference over bootstraps, 95% t-interval, wins/losses, Wilcoxon p.", "",
                  "| Metric | vs | " + " | ".join(f"≤ {b:g}" for b in budgets) + " |",
                  "|---|---|" + "---|" * len(budgets)]
        for metric in ("PC", "F1"):
            for other in methods:
                if other == reference:
                    continue
                cells = []
                for b in budgets:
                    c = paired_comparison(rows, reference, other, metric, b)
                    cells.append("–" if c is None else
                                 f"{c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
                                 f"{c['wins']}/{c['losses']} p={c['p_wilcoxon']:.2g}")
                lines.append(f"| {metric} | {other} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def ablation_report(rows: Sequence[Dict], budgets: Sequence[float] = (0.01, 0.05)) -> str:
    method = next(r["method"] for r in rows)
    """Effect of the cheap filters on F1 and on the number of pairs the matcher scores."""
    by_filter: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        by_filter[r["filters"]].append(r)
    lines = [f"# Filter ablation ({method}, settings chosen on training data)", "",
             "| Filters | Budget | Comparisons (LSH) | Pairs scored | Duplicates left after filters | F1 |",
             "|---|---|---|---|---|---|"]
    for name, rs in by_filter.items():
        for b in budgets:
            sel = list(selected(rs, method, b).values())
            if not sel:
                continue
            mean = lambda k: np.mean([r[k] for r in sel if r.get(k) is not None])  # noqa: E731
            kept = np.mean([r["duplicates_after_filters"] / r["duplicates_total"] for r in sel])
            f1 = [r["F1"] for r in sel if r.get("F1") is not None]
            lines.append(f"| {name} | ≤ {b:g} | {mean('comparisons'):.0f} | {mean('scored_pairs'):.0f} | "
                         f"{kept:.3f} | {np.mean(f1):.3f} ± {np.std(f1, ddof=1) if len(f1) > 1 else 0:.3f} |")
    return "\n".join(lines) + "\n"


def timing_table(rows: Sequence[Dict], methods: Sequence[str], ref_rows: Sequence[Dict],
                 budgets: Sequence[float]) -> List[str]:
    """Mean wall-clock seconds on the test split (hash seed(s) where the matcher ran)."""
    if not ref_rows or ref_rows[0].get("total_seconds") is None:
        return []
    ref = float(np.mean([r["total_seconds"] for r in ref_rows]))
    lines = ["## Running time on the test split (seconds)", "",
             "MinHash + banding / filters / matcher (features, classifier, clustering) = total, "
             f"and the share of the all-pairs time ({ref:.2f} s).", "",
             "| Method | " + " | ".join(f"≤ {b:g}" for b in budgets) + " |", "|---|" + "---|" * len(budgets)]
    for m in methods:
        cells = []
        for b in budgets:
            sel = [r for r in selected(rows, m, b).values() if r.get("total_seconds") is not None]
            if not sel:
                cells.append("–")
                continue
            mean = {k: float(np.mean([r[k] for r in sel])) for k in TIMES}
            cells.append(f"{mean['lsh_seconds']:.2f} / {mean['filter_seconds']:.2f} / "
                         f"{mean['match_seconds']:.2f} = {mean['total_seconds']:.2f} "
                         f"({mean['total_seconds'] / ref:.0%})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return lines + [""]
