"""Duplicate detection on the LSH candidate pairs.

A pairwise classifier scores each candidate pair from cheap similarity
features. Pairs above a threshold are merged greedily (highest score first)
into clusters that never hold two products of the same shop. All pairs inside
a cluster are predicted duplicates.
"""
from __future__ import annotations

import itertools
from difflib import SequenceMatcher
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import classification_metrics
from .representations import ProductView, title_qgrams

Pair = Tuple[int, int]

FEATURE_NAMES = [
    "title_qgram_jaccard", "title_token_jaccard", "code_exact", "code_similarity",
    "attr_agree_ratio", "attr_conflicts", "brand", "size", "refresh", "vres", "panel",
]
_COMPARED_ATTRS = ("brand", "size", "refresh", "vres", "panel")


def _jaccard(a: Set, b: Set) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def _agreement(x: Optional[str], y: Optional[str]) -> float:
    if x is None or y is None:
        return 0.0
    return 1.0 if x == y else -1.0


class PairFeaturizer:
    """Computes (and caches) the feature vector of a pair of product views."""

    def __init__(self, views: Sequence[ProductView], q: int = 3):
        self.views = views
        self.qgrams = [title_qgrams(v, q) for v in views]
        self._cache: Dict[Pair, np.ndarray] = {}

    def __call__(self, i: int, j: int) -> np.ndarray:
        key = (i, j)
        if key not in self._cache:
            self._cache[key] = self._compute(i, j)
        return self._cache[key]

    def matrix(self, pairs: Sequence[Pair]) -> np.ndarray:
        if not pairs:
            return np.empty((0, len(FEATURE_NAMES)))
        return np.vstack([self(i, j) for i, j in pairs])

    def _compute(self, i: int, j: int) -> np.ndarray:
        a, b = self.views[i], self.views[j]
        code_sim = max((SequenceMatcher(None, x, y).ratio() for x in a.codes for y in b.codes),
                       default=0.0)
        shared = set(a.attrs) & set(b.attrs)
        agree = sum(a.attrs[k] == b.attrs[k] for k in shared)
        return np.array([
            _jaccard(self.qgrams[i], self.qgrams[j]),
            _jaccard(a.title_tokens, b.title_tokens),
            float(bool(a.codes & b.codes)),
            code_sim,
            agree / len(shared) if shared else 0.0,
            float(len(shared) - agree),
            *(_agreement(a.attrs.get(k), b.attrs.get(k)) for k in _COMPARED_ATTRS),
        ])


def cluster_pairs(views: Sequence[ProductView], scored: Sequence[Tuple[float, Pair]],
                  threshold: float, forbid_same_shop: bool = True) -> Set[Pair]:
    """Greedy constrained single-linkage; returns all within-cluster pairs."""
    parent = list(range(len(views)))
    shops: List[Set[str]] = [{v.shop} for v in views]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for score, (i, j) in sorted(scored, reverse=True):
        if score < threshold:
            break
        ri, rj = find(i), find(j)
        if ri == rj or (forbid_same_shop and shops[ri] & shops[rj]):
            continue
        parent[rj] = ri
        shops[ri] |= shops[rj]

    clusters: Dict[int, List[int]] = {}
    for x in range(len(views)):
        clusters.setdefault(find(x), []).append(x)
    return {pair for members in clusters.values() if len(members) > 1
            for pair in itertools.combinations(sorted(members), 2)}


class Matcher:
    """Pairwise classifier with a clustering threshold tuned for F1 on training data."""

    def __init__(self, model: str = "logreg", forbid_same_shop: bool = True, seed: int = 0):
        self.model_name = model
        self.forbid_same_shop = forbid_same_shop
        self.seed = seed
        self.model = None
        self.threshold = 0.5

    def _new_model(self):
        if self.model_name == "logreg":
            return make_pipeline(StandardScaler(),
                                 LogisticRegression(class_weight="balanced", max_iter=2000))
        if self.model_name == "gbt":
            return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                                  class_weight="balanced", random_state=self.seed)
        raise ValueError(f"unknown model {self.model_name!r}")

    def fit(self, featurizer: PairFeaturizer, candidates: Set[Pair], gold: Set[Pair]) -> "Matcher":
        pairs = sorted(candidates)
        y = np.array([p in gold for p in pairs], dtype=int)
        if y.sum() == 0 or y.sum() == len(y):
            self.model = None  # degenerate training set: predict nothing
            return self
        self.model = self._new_model().fit(featurizer.matrix(pairs), y)
        scored = list(zip(self._scores(featurizer, pairs), pairs))
        best = max(np.arange(0.05, 1.0, 0.05), key=lambda t: classification_metrics(
            cluster_pairs(featurizer.views, scored, t, self.forbid_same_shop), gold)["F1"])
        self.threshold = float(best)
        return self

    def _scores(self, featurizer: PairFeaturizer, pairs: Sequence[Pair]) -> np.ndarray:
        return self.model.predict_proba(featurizer.matrix(pairs))[:, 1]

    def predict(self, featurizer: PairFeaturizer, candidates: Set[Pair]) -> Set[Pair]:
        if self.model is None or not candidates:
            return set()
        pairs = sorted(candidates)
        scored = list(zip(self._scores(featurizer, pairs), pairs))
        return cluster_pairs(featurizer.views, scored, self.threshold, self.forbid_same_shop)
