"""Gold pairs, candidate filters and the evaluation measures (PQ, PC, F1*, F1)."""
from __future__ import annotations

import itertools
from collections import defaultdict
from typing import Dict, Sequence, Set, Tuple

from .data import Product
from .representations import ProductView

Pair = Tuple[int, int]


def gold_pairs(products: Sequence[Product]) -> Set[Pair]:
    """True duplicate pairs (positions in ``products``) according to the model IDs."""
    groups = defaultdict(list)
    for pos, p in enumerate(products):
        groups[p.model_id].append(pos)
    return {pair for members in groups.values() for pair in itertools.combinations(members, 2)}


def filter_candidates(pairs: Set[Pair], views: Sequence[ProductView], *, same_shop: bool = True,
                      brand: bool = True, size_tolerance: float = 1.5) -> Set[Pair]:
    """Drop candidate pairs that a constant-time check rules out.

    * ``same_shop``: two descriptions from one shop are assumed to be different
      products (this loses 12 of the 399 duplicate pairs of the full data set).
    * ``brand``: both brands known and different.
    * ``size_tolerance``: both screen sizes known and further apart than this (inches).
    """
    kept = set()
    for i, j in pairs:
        a, b = views[i], views[j]
        if same_shop and a.shop == b.shop:
            continue
        if brand and a.brand and b.brand and a.brand != b.brand:
            continue
        if size_tolerance is not None and a.size and b.size and abs(a.size - b.size) > size_tolerance:
            continue
        kept.add((i, j))
    return kept


def _harmonic(x: float, y: float) -> float:
    return 2 * x * y / (x + y) if x + y else 0.0


def lsh_metrics(candidates: Set[Pair], gold: Set[Pair], n_items: int) -> Dict[str, float]:
    """Pair quality, pair completeness, F1* and fraction of comparisons."""
    return lsh_metrics_from_counts(len(candidates), len(candidates & gold), len(gold), n_items)


def lsh_metrics_from_counts(comparisons: int, found: int, n_gold: int, n_items: int) -> Dict[str, float]:
    total = n_items * (n_items - 1) // 2
    pq = found / comparisons if comparisons else 0.0
    pc = found / n_gold if n_gold else 0.0
    return {
        "comparisons": comparisons,
        "fraction": comparisons / total if total else 0.0,
        "duplicates_found": found,
        "duplicates_total": n_gold,
        "PQ": pq,
        "PC": pc,
        "F1_star": _harmonic(pq, pc),
    }


def classification_metrics(predicted: Set[Pair], gold: Set[Pair]) -> Dict[str, float]:
    """Pair-level precision, recall and F1 of the final duplicate predictions."""
    tp = len(predicted & gold)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    return {"TP": tp, "FP": len(predicted) - tp, "FN": len(gold) - tp,
            "precision": precision, "recall": recall, "F1": _harmonic(precision, recall)}
