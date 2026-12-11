"""Failure analysis of the combined view.

Reruns the bootstraps of the final experiment for the combined view only, with
the first set of hash functions (the one the classifier uses), selects the LSH
threshold per budget on the training split, and traces every test duplicate
pair: missed by LSH, removed by a filter, missed by the classifier, or found.
It also characterises the false positives. Counts are summed over bootstraps.

    PYTHONPATH=. .venv/bin/python scripts/failure_analysis.py [--bootstraps 20]
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dupdetect.data import load_products  # noqa: E402
from dupdetect.experiment import (Config, SplitState, _split_stats, bootstrap_split,  # noqa: E402
                                  candidates, configurations, decode, select_for_budgets)
from dupdetect.matcher import Matcher, PairFeaturizer  # noqa: E402
from dupdetect.metrics import classification_metrics  # noqa: E402
from dupdetect.representations import (attribute_tokens, build_views, prune_frequent,  # noqa: E402
                                       title_qgrams)


def _jaccard(a, b) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _kind(vi, vj) -> str:
    """Whether a pair involves a title without a model code, or how the codes relate."""
    if not vi.codes or not vj.codes:
        return "codeless"
    return "same_code" if vi.codes & vj.codes else "diff_code"


def _id_variant(a: str, b: str) -> bool:
    """Gold model IDs that only differ in punctuation, a prefix or a suffix."""
    a, b = (re.sub(r"[^A-Z0-9]", "", x.upper()) for x in (a, b))
    return a == b or a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstraps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", type=float, nargs="+", default=[0.01, 0.05])
    args = parser.parse_args()

    products = load_products()
    cfg = Config(methods=("concat",), budgets=tuple(args.budgets))
    counts = {b: Counter() for b in cfg.budgets}
    jaccard = {b: Counter() for b in cfg.budgets}
    f1 = {b: [] for b in cfg.budgets}

    for boot in range(args.bootstraps):
        # Same split and hash seed as run_bootstrap(..., hash seed 0).
        train_idx, test_idx = bootstrap_split(len(products), np.random.default_rng(args.seed + boot))
        train_p, test_p = [products[i] for i in train_idx], [products[i] for i in test_idx]
        train_v, test_v = build_views(train_p), build_views(test_p)
        hash_seed = args.seed * 100_000 + boot * 1_000
        train = SplitState(train_p, cfg, hash_seed, views=train_v)
        test = SplitState(test_p, cfg, hash_seed, views=test_v)
        stats = {s: _split_stats(train, candidates(train, s)) for s in configurations(cfg)}
        tokens = [a | b for a, b in zip(prune_frequent([title_qgrams(v, cfg.q) for v in test_v], cfg.max_df),
                                        [attribute_tokens(v) for v in test_v])]

        for setting, budgets in select_for_budgets(stats, cfg.budgets).items():
            cand = candidates(test, setting)
            raw, kept = decode(cand.raw, test.n), decode(cand.filtered, test.n)
            matcher = Matcher("logreg", forbid_same_shop=True, seed=args.seed)
            matcher.fit(train.featurizer, decode(candidates(train, setting).filtered, train.n), train.gold)
            predicted = matcher.predict(PairFeaturizer(test_v), kept)
            for budget in budgets:
                c, jac = counts[budget], jaccard[budget]
                f1[budget].append(classification_metrics(predicted, test.gold)["F1"])
                for i, j in test.gold:
                    kind = _kind(test_v[i], test_v[j])
                    c["duplicates"] += 1
                    c[f"duplicates_{kind}"] += 1
                    jac["all"] += _jaccard(tokens[i], tokens[j])
                    if (i, j) not in raw:
                        stage = "missed_by_lsh"
                        jac[stage] += _jaccard(tokens[i], tokens[j])
                    elif (i, j) not in kept:
                        stage = "removed_by_filter"
                    elif (i, j) not in predicted:
                        stage = "missed_by_classifier"
                    else:
                        stage = "found"
                    c[stage] += 1
                    c[f"{stage}_{kind}"] += 1
                for i, j in predicted - test.gold:
                    vi, vj = test_v[i], test_v[j]
                    c["false_positives"] += 1
                    c["false_positives_same_brand_and_size"] += bool(
                        vi.brand and vi.brand == vj.brand and vi.size and vi.size == vj.size)
                    c["false_positives_id_variant"] += _id_variant(test_p[i].model_id, test_p[j].model_id)
                    sim = max((SequenceMatcher(None, x, y).ratio() for x in vi.codes for y in vj.codes),
                              default=None)
                    c["false_positives_" + ("codeless" if sim is None else
                                            "similar_code" if sim >= 0.8 else "other_code")] += 1
        print(f"bootstrap {boot + 1}/{args.bootstraps} done", file=sys.stderr, flush=True)

    for budget in cfg.budgets:
        c = counts[budget]
        tp, fp = c["found"], c["false_positives"]
        print(f"\nbudget {budget:g}: mean F1 {np.mean(f1[budget]):.3f}, "
              f"pooled precision {tp / (tp + fp):.3f}, "
              f"precision if ID variants count as correct {(tp + c['false_positives_id_variant']) / (tp + fp):.3f}")
        print(f"  mean Jaccard: all duplicates {jaccard[budget]['all'] / c['duplicates']:.2f}, "
              f"missed by LSH {jaccard[budget]['missed_by_lsh'] / max(c['missed_by_lsh'], 1):.2f}")
        for key in sorted(c):
            print(f"  {key}: {c[key]}")


if __name__ == "__main__":
    main()
