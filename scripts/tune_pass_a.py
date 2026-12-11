"""Choose the Pass A representation on TRAINING data only.

For each variant, pairs of training products are ranked by their exact Jaccard
similarity: the ranking that MinHash LSH approximates. PC is then reported
when only the top x% of pairs are compared ("ideal LSH"). The bootstraps use
seeds 1000-1003, disjoint from the evaluation seed (42), and only their
training (in-bag) products are used.

    .venv/bin/python scripts/tune_pass_a.py
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Set

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dupdetect.data import Product, clean_title, load_products  # noqa: E402
from dupdetect.experiment import bootstrap_split  # noqa: E402
from dupdetect.metrics import gold_pairs  # noqa: E402
from dupdetect.representations import GENERIC_WORDS, attribute_tokens, build_views, prune_frequent  # noqa: E402

FRACTIONS = (0.005, 0.01, 0.02, 0.05, 0.1)
SEEDS = range(1000, 1004)


def ideal_pc(sets: Sequence[Set[str]], gold, n: int) -> List[float]:
    vocab: Dict[str, int] = {}
    rows, cols = [], []
    for i, s in enumerate(sets):
        for t in s:
            rows.append(i)
            cols.append(vocab.setdefault(t, len(vocab)))
    X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, max(1, len(vocab))))
    inter = (X @ X.T).toarray()
    size = np.asarray(X.sum(1)).ravel()
    union = size[:, None] + size[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    iu = np.triu_indices(n, 1)
    scores = jac[iu] + np.random.default_rng(0).random(len(iu[0])) * 1e-9  # random tie-break
    is_dup = np.zeros(len(scores), bool)
    gi = np.array([i for i, _ in gold])
    gj = np.array([j for _, j in gold])
    is_dup[gi * n - gi * (gi + 1) // 2 + (gj - gi - 1)] = True
    hits = np.cumsum(is_dup[np.argsort(-scores)])
    return [hits[int(f * len(scores)) - 1] / len(gold) for f in FRACTIONS]


def qgrams_joined(words: Sequence[str], q: int) -> Set[str]:
    s = "".join(words)
    return {s[i:i + q] for i in range(max(1, len(s) - q + 1))}


def qgrams_per_word(words: Sequence[str], q: int) -> Set[str]:
    out: Set[str] = set()
    for w in words:
        out |= {w} if len(w) <= q else {w[i:i + q] for i in range(len(w) - q + 1)}
    return out


def variants(products: Sequence[Product]) -> Dict[str, Callable[[], List[Set[str]]]]:
    words = [clean_title(p.title).split() for p in products]
    stripped = [[w for w in ws if w not in GENERIC_WORDS] or ws for ws in words]
    df = Counter(w for ws in words for w in set(ws))
    by_df = {t: [[w for w in ws if df[w] <= t * len(words)] or ws for ws in words] for t in (0.05, 0.2)}
    out: Dict[str, Callable[[], List[Set[str]]]] = {}
    for q in (3, 4, 5, 6):
        out[f"whole title, q={q}"] = lambda q=q: [qgrams_joined(ws, q) for ws in words]
        out[f"per word, q={q}"] = lambda q=q: [qgrams_per_word(ws, q) for ws in words]
        out[f"per word, generic removed, q={q}"] = lambda q=q: [qgrams_per_word(ws, q) for ws in stripped]
        for t, ws_t in by_df.items():
            out[f"per word, words in >{t:.0%} removed, q={q}"] = (
                lambda q=q, ws_t=ws_t: [qgrams_per_word(ws, q) for ws in ws_t])
    return out


def main() -> None:
    products = load_products()
    results: Dict[str, List[List[float]]] = {}
    for seed in SEEDS:
        train_idx, _ = bootstrap_split(len(products), np.random.default_rng(seed))
        train = [products[i] for i in train_idx]
        gold, n = gold_pairs(train), len(train)
        views = build_views(train)
        cands = variants(train)
        cands["Pass B: attributes"] = lambda: [attribute_tokens(v) for v in views]
        for name, make in cands.items():
            sets = make()
            for max_df in ((1.0, 0.5, 0.2) if not name.startswith("Pass B") else (1.0,)):
                pcs = ideal_pc(prune_frequent(sets, max_df), gold, n)
                results.setdefault(f"{name}, max_df={max_df}", []).append(pcs)
    ranked = sorted(results.items(), key=lambda kv: -np.mean(kv[1], axis=0)[:3].mean())
    print("variant".ljust(52) + "".join(f"PC@{f:<7}" for f in FRACTIONS))
    for name, pcs in ranked:
        print(name.ljust(52) + "".join(f"{x:<10.3f}" for x in np.mean(pcs, axis=0)))


if __name__ == "__main__":
    main()
