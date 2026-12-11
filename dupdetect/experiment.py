"""Bootstrap evaluation of single-pass and multi-pass LSH (+ the matcher).

Methods:

* ``model_words``  - MSMP+ representation as published (baseline, single pass)
* ``model_words_strong`` - stronger MSMP+-style baseline using our title cleaning
* ``title_qgrams`` - Pass A alone
* ``attributes``   - Pass B alone
* ``concat``       - control: ONE pass over the union of A's and B's tokens with
                     as many hash functions as A and B together
* ``multipass``    - Pass A OR Pass B, every (t_A, t_B) combination
* ``multipass_routed`` - like ``multipass``, but Pass B only generates pairs in
                     which at least one product has no model code in its title
                     (the products Pass A cannot match well)
* ``multipass_and`` - (Pass A at a loose t_A AND Pass B at a loose t_B) OR
                     Pass A at a strict t_C: both views must agree, unless the
                     title alone is very similar. Prototype: it builds both
                     loose candidate sets and intersects them.
* ``crossband``    - the same AND without building per-view candidate sets:
                     every band hashes r_A rows of Pass A's signature together
                     with r_B rows of Pass B's, optionally OR strict Pass A
                     bands from Pass A's remaining hash functions. Uses at most
                     as many hash functions as ``concat``.
* ``all_pairs``    - no LSH, every filtered pair goes to the matcher (reference)

Sweep. Like the MSMP+ paper, each single pass is swept over target LSH
thresholds t. For each t the (bands, rows) setting is chosen from the first
``bands * rows <= n_hashes`` hash functions, which gives a fine sweep instead
of only the divisors of the signature length.

Choosing a setting without looking at the test data. Multi-pass has far more
settings than a single pass, so taking the best one per budget on the test
data would favour it. Instead, for every method and every budget (fraction of
comparisons) the setting is chosen on the TRAINING split: the highest training
PC whose training fraction stays within the budget. The column
``selected_budgets`` marks those settings; ``dupdetect.analysis`` reports
their test results.

Counting convention (as in MSMP/MSMP+): a *comparison* is an LSH candidate pair.
PQ, PC, F1* and the fraction of comparisons are measured on the raw LSH
candidates. The cheap filters (same shop, brand, size) belong to the matcher:
they discard candidates in constant time before any similarity is computed.
``scored_pairs`` records how many candidates the classifier actually scored.

Hash noise. MinHash itself is random, and on test sets with ~55 duplicate pairs
the choice of hash functions moves PC by up to 0.1. Each bootstrap is
therefore run with ``hash_seeds`` independent sets of hash functions (settings
are chosen on training data per seed); ``analysis`` averages over the seeds
within a bootstrap. The matcher runs for the first ``matcher_hash_seeds`` only.

Timing. ``minhash_seconds`` + ``banding_seconds`` = ``lsh_seconds`` (the
signatures of the passes the method uses, and its banding), ``filter_seconds``
for the cheap filters and ``match_seconds`` for the classifier and clustering,
all on the test split.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .data import Product
from .lsh import band_setting, cross_view_candidates, lsh_candidates, lsh_threshold, minhash_signatures
from .matcher import Matcher, PairFeaturizer
from .metrics import classification_metrics, filter_candidates, gold_pairs, lsh_metrics_from_counts
from .representations import (ProductView, attribute_tokens, build_views, model_words_strong,
                              msmp_plus_model_words, prune_frequent, title_qgrams)

Pair = Tuple[int, int]
SINGLE_PASS_METHODS = ("model_words", "model_words_strong", "title_qgrams", "attributes", "concat")
MULTIPASS_METHODS = ("multipass", "multipass_routed", "multipass_and", "crossband")
ALL_METHODS = SINGLE_PASS_METHODS + MULTIPASS_METHODS
# Signatures of the two views as used by the multi-view methods (n_hashes each). The
# single-pass methods hash their own token sets with 2 * n_hashes, the same total budget.
MULTIPASS_PASSES = ("pass_a", "pass_b")
AND_LOOSE_THRESHOLDS = tuple(round(0.05 * k, 2) for k in range(1, 11))  # 0.05 ... 0.5
AND_STRICT_THRESHOLDS = (None, 0.5, 0.6, 0.7, 0.8, 0.9)                  # None: no OR part
CROSS_ROWS_A = (1, 2, 3, 4, 6, 8)
CROSS_ROWS_B = (1, 2, 3, 4, 6)
CROSS_BANDS = (4, 8, 15, 30, 60)
CROSS_STRICT_THRESHOLDS = (None, 0.6, 0.7, 0.8, 0.9)
MIN_STRICT_HASHES = 20  # strict Pass A bands need at least this many unused hash functions
THRESHOLDS = tuple(round(0.025 * k, 3) for k in range(1, 40))        # 0.025 ... 0.975
MULTIPASS_THRESHOLDS = tuple(round(0.05 * k, 2) for k in range(1, 20))  # 0.05 ... 0.95
BUDGETS = (0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03,
           0.05, 0.075, 0.1, 0.15, 0.2)


@dataclass
class Config:
    n_hashes: int = 240             # per view in multi-view methods; single passes get 2x
    thresholds: Sequence[float] = THRESHOLDS
    multipass_thresholds: Sequence[float] = MULTIPASS_THRESHOLDS
    budgets: Sequence[float] = BUDGETS
    q: int = 5                      # character q-gram length for Pass A
    max_df: float = 0.5             # drop q-grams in more than this share of products
    same_shop_filter: bool = True
    brand_filter: bool = True
    size_tolerance: Optional[float] = 1.5
    matcher: Optional[str] = "logreg"   # None, "logreg" or "gbt"
    max_matcher_fraction: float = 0.1   # single-pass settings above this skip the matcher
    all_pairs_reference: bool = True
    methods: Sequence[str] = SINGLE_PASS_METHODS + ("multipass",)
    and_loose_thresholds: Sequence[float] = AND_LOOSE_THRESHOLDS
    and_strict_thresholds: Sequence[Optional[float]] = AND_STRICT_THRESHOLDS
    cross_rows_a: Sequence[int] = CROSS_ROWS_A
    cross_rows_b: Sequence[int] = CROSS_ROWS_B
    cross_bands: Sequence[int] = CROSS_BANDS
    cross_strict_thresholds: Sequence[Optional[float]] = CROSS_STRICT_THRESHOLDS
    hash_seeds: int = 1                 # independent sets of hash functions per bootstrap
    matcher_hash_seeds: int = 1         # run the matcher for the first this-many seeds


def bootstrap_split(n: int, rng: np.random.Generator) -> Tuple[List[int], List[int]]:
    """Draw ``n`` indices with replacement: unique draws train, the rest test."""
    drawn = set(rng.integers(0, n, size=n).tolist())
    return sorted(drawn), sorted(set(range(n)) - drawn)


def encode(pairs: Set[Pair], n: int) -> np.ndarray:
    """Pairs as a sorted array of ``i * n + j`` codes (fast unions and lookups)."""
    if not pairs:
        return np.empty(0, dtype=np.int64)
    arr = np.fromiter((i * n + j for i, j in pairs), dtype=np.int64, count=len(pairs))
    arr.sort()
    return arr


def decode(codes: np.ndarray, n: int) -> Set[Pair]:
    return set(zip((codes // n).tolist(), (codes % n).tolist()))


class SplitState:
    """Representations, signatures and cached candidate sets for one data split."""

    def __init__(self, products: Sequence[Product], cfg: Config, seed: int,
                 views: Optional[List[ProductView]] = None):
        self.products = list(products)
        self.cfg = cfg
        self.n = len(self.products)
        self.views: List[ProductView] = views if views is not None else build_views(self.products)
        self.gold = gold_pairs(self.products)
        self.gold_codes = encode(self.gold, self.n)
        self.featurizer = PairFeaturizer(self.views)
        self.codeless = [not v.codes for v in self.views]  # title has no model-code-like token

        a = prune_frequent([title_qgrams(v, cfg.q) for v in self.views], cfg.max_df)
        b = [attribute_tokens(v) for v in self.views]
        token_sets = {
            "title_qgrams": a,
            "attributes": b,
            "model_words": msmp_plus_model_words(self.products),
            "model_words_strong": [model_words_strong(v, p) for v, p in zip(self.views, self.products)],
            "concat": [x | y for x, y in zip(a, b)],
            MULTIPASS_PASSES[0]: a,
            MULTIPASS_PASSES[1]: b,
        }
        self.signatures: Dict[str, np.ndarray] = {}
        self.minhash_seconds: Dict[str, float] = {}
        for k, (name, sets) in enumerate(token_sets.items()):
            start = time.perf_counter()
            self.signatures[name] = minhash_signatures(sets, n_hashes(cfg, name), seed=seed + k)
            self.minhash_seconds[name] = time.perf_counter() - start
        # key -> (raw codes, filtered codes, banding seconds, filter seconds)
        self._cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray, float, float]] = {}

    def _banded(self, key: Tuple, make) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if key not in self._cache:
            start = time.perf_counter()
            raw = make()
            banding = time.perf_counter() - start
            start = time.perf_counter()
            filt = self._filter(raw)
            filtering = time.perf_counter() - start
            self._cache[key] = (encode(raw, self.n), encode(filt, self.n), banding, filtering)
        return self._cache[key]

    def candidates(self, name: str, t: float, routed: bool = False):
        """One pass: (raw codes, filtered codes, banding seconds, filter seconds).

        ``routed``: only pairs with at least one code-less product are generated.
        """
        def make():
            bands, rows = band_setting(n_hashes(self.cfg, name), t)
            return lsh_candidates(self.signatures[name], rows, bands,
                                  eligible=self.codeless if routed else None)
        return self._banded((name, t, routed), make)

    def cross(self, rows_a: int, rows_b: int, bands: int):
        """Cross-view bands over Pass A's and Pass B's signatures (AND inside a band)."""
        return self._banded(("cross", rows_a, rows_b, bands), lambda: cross_view_candidates(
            self.signatures[MULTIPASS_PASSES[0]], self.signatures[MULTIPASS_PASSES[1]],
            rows_a, rows_b, bands))

    def strict(self, t: float, offset: int):
        """Pass A bands built only from its hash functions ``offset`` onwards (unused ones)."""
        def make():
            sig = self.signatures[MULTIPASS_PASSES[0]][offset:]
            bands, rows = band_setting(sig.shape[0], t)
            return lsh_candidates(sig, rows, bands)
        return self._banded(("strict", t, offset), make)

    def all_pairs(self):
        """No LSH: every pair, and every pair surviving the filters."""
        return self._banded(("all_pairs",),
                            lambda: {(i, j) for i in range(self.n) for j in range(i + 1, self.n)})

    def found(self, codes: np.ndarray) -> int:
        return int(np.isin(self.gold_codes, codes, assume_unique=True).sum())

    def _filter(self, pairs: Set[Pair]) -> Set[Pair]:
        return filter_candidates(pairs, self.views, same_shop=self.cfg.same_shop_filter,
                                 brand=self.cfg.brand_filter,
                                 size_tolerance=self.cfg.size_tolerance)


def n_hashes(cfg: Config, name: str) -> int:
    """Signature length: every method gets the same total budget of 2 * n_hashes."""
    return cfg.n_hashes if name in MULTIPASS_PASSES else 2 * cfg.n_hashes


Setting = Tuple[str, Tuple[Tuple[str, object], ...]]  # (method, ((parameter, value), ...))


def _setting(method: str, **params) -> Setting:
    return method, tuple(params.items())


def configurations(cfg: Config) -> List[Setting]:
    out: List[Setting] = []
    for method in cfg.methods:
        if method in ("multipass", "multipass_routed"):
            out += [_setting(method, t_a=ta, t_b=tb) for ta in cfg.multipass_thresholds
                    for tb in cfg.multipass_thresholds]
        elif method == "multipass_and":
            out += [_setting(method, t_a=ta, t_b=tb, t_c=tc) for ta in cfg.and_loose_thresholds
                    for tb in cfg.and_loose_thresholds for tc in cfg.and_strict_thresholds]
        elif method == "crossband":
            for ra in cfg.cross_rows_a:
                for rb in cfg.cross_rows_b:
                    for b in cfg.cross_bands:
                        if b * ra > cfg.n_hashes or b * rb > cfg.n_hashes:
                            continue
                        for tc in cfg.cross_strict_thresholds:
                            if tc is not None and cfg.n_hashes - b * ra < MIN_STRICT_HASHES:
                                continue
                            out.append(_setting(method, cross_rows_a=ra, cross_rows_b=rb,
                                                cross_bands=b, t_c=tc))
        else:
            out += [_setting(method, t_a=t) for t in cfg.thresholds]
    return out


@dataclass
class Candidates:
    raw: np.ndarray          # LSH candidate pairs (codes)
    filtered: np.ndarray     # after the cheap filters
    generated: int           # pairs emitted by all passes before they were combined
    lsh_seconds: float       # MinHash of the passes used + banding + combining
    filter_seconds: float


def candidates(state: SplitState, setting: Setting) -> Candidates:
    method, params = setting
    p = dict(params)
    ta, tb, tc = p.get("t_a"), p.get("t_b"), p.get("t_c")
    if method == "all_pairs":
        raw, filt, banding, filtering = state.all_pairs()
        return Candidates(raw, filt, len(raw), 0.0, filtering)

    if method == "crossband":
        parts = [state.cross(p["cross_rows_a"], p["cross_rows_b"], p["cross_bands"])]
        if tc is not None:
            parts.append(state.strict(tc, offset=p["cross_bands"] * p["cross_rows_a"]))
        signatures, combine = MULTIPASS_PASSES, "union"
    elif method in ("multipass", "multipass_routed"):
        parts = [state.candidates(MULTIPASS_PASSES[0], ta),
                 state.candidates(MULTIPASS_PASSES[1], tb, routed=method == "multipass_routed")]
        signatures, combine = MULTIPASS_PASSES, "union"
    elif method == "multipass_and":
        parts = [state.candidates(MULTIPASS_PASSES[0], ta), state.candidates(MULTIPASS_PASSES[1], tb)]
        if tc is not None:
            parts.append(state.candidates(MULTIPASS_PASSES[0], tc))
        signatures, combine = MULTIPASS_PASSES, "and_or"
    else:
        parts = [state.candidates(method, ta)]
        signatures, combine = (method,), "union"

    start = time.perf_counter()
    if combine == "and_or":
        raw = np.intersect1d(parts[0][0], parts[1][0], assume_unique=True)
        filt = np.intersect1d(parts[0][1], parts[1][1], assume_unique=True)
        if len(parts) == 3:
            raw, filt = np.union1d(raw, parts[2][0]), np.union1d(filt, parts[2][1])
    else:
        raw, filt = parts[0][0], parts[0][1]
        for part in parts[1:]:
            raw, filt = np.union1d(raw, part[0]), np.union1d(filt, part[1])
    combining = time.perf_counter() - start
    lsh_seconds = (sum(state.minhash_seconds[s] for s in signatures)
                   + sum(part[2] for part in parts) + combining)
    return Candidates(raw, filt, sum(len(part[0]) for part in parts), lsh_seconds,
                      sum(part[3] for part in parts))


def select_for_budgets(train_stats: Dict[Setting, Dict], budgets: Sequence[float]) -> Dict[Setting, List[float]]:
    """Per method and budget: the setting with the best training PC within the budget.

    Ties go to the smaller training fraction. Uses training data only.
    """
    chosen: Dict[Setting, List[float]] = {}
    methods = {s[0] for s in train_stats}
    for method in methods:
        settings = [s for s in train_stats if s[0] == method]
        for budget in budgets:
            feasible = [s for s in settings if train_stats[s]["fraction"] <= budget]
            if not feasible:
                continue
            best = max(feasible, key=lambda s: (train_stats[s]["PC"], -train_stats[s]["fraction"]))
            chosen.setdefault(best, []).append(budget)
    return chosen


def _describe(cfg: Config, setting: Setting) -> Dict:
    method, params = setting
    p = dict(params)
    row: Dict = {"method": method, "setting": ";".join(f"{k}={v}" for k, v in params), **p}
    ta, tb, tc = p.get("t_a"), p.get("t_b"), p.get("t_c")
    if method == "all_pairs":
        return row
    if method == "crossband":
        row["hashes_used"] = p["cross_bands"] * (p["cross_rows_a"] + p["cross_rows_b"])
        if tc is not None:
            left = cfg.n_hashes - p["cross_bands"] * p["cross_rows_a"]
            bands, rows = band_setting(left, tc)
            row["bands_c"], row["rows_c"], row["lsh_t_c"] = bands, rows, lsh_threshold(0, rows, bands)
            row["hashes_used"] += bands * rows
        return row
    multi = method in MULTIPASS_METHODS
    for key, t, name in (("a", ta, MULTIPASS_PASSES[0] if multi else method),
                         ("b", tb, MULTIPASS_PASSES[1]), ("c", tc, MULTIPASS_PASSES[0])):
        if t is None:
            continue
        bands, rows = band_setting(n_hashes(cfg, name), t)
        row[f"bands_{key}"], row[f"rows_{key}"] = bands, rows
        row[f"lsh_t_{key}"] = lsh_threshold(0, rows, bands)  # threshold actually used
    return row


def _split_stats(state: SplitState, cand: Candidates) -> Dict:
    stats = lsh_metrics_from_counts(len(cand.raw), state.found(cand.raw), len(state.gold), state.n)
    stats.update(scored_pairs=len(cand.filtered), duplicates_after_filters=state.found(cand.filtered),
                 generated_pairs=cand.generated, lsh_seconds=cand.lsh_seconds,
                 filter_seconds=cand.filter_seconds)
    return stats


def _run_hash_seed(train_products, test_products, train_views, test_views, cfg: Config,
                   b: int, h: int, hash_seed: int, seed: int, with_reference: bool) -> List[Dict]:
    train = SplitState(train_products, cfg, hash_seed, views=train_views)
    test = SplitState(test_products, cfg, hash_seed, views=test_views)

    settings = configurations(cfg)
    train_stats: Dict[Setting, Dict] = {}
    test_stats: Dict[Setting, Dict] = {}
    for s in settings:
        train_stats[s] = _split_stats(train, candidates(train, s))
        test_stats[s] = _split_stats(test, candidates(test, s))
    selected = select_for_budgets(train_stats, cfg.budgets)

    if with_reference:
        ref: Setting = ("all_pairs", ())
        settings.append(ref)
        test_stats[ref] = _split_stats(test, candidates(test, ref))
        train_stats[ref] = {"fraction": 1.0, "PC": None}

    use_matcher = cfg.matcher and h < cfg.matcher_hash_seeds
    rows_out = []
    for s in settings:
        row = {"bootstrap": b, "hash_seed": h, "n_test": test.n, "n_train": train.n,
               **_describe(cfg, s),
               "train_fraction": train_stats[s]["fraction"], "train_PC": train_stats[s]["PC"],
               "selected_budgets": ";".join(str(x) for x in selected.get(s, [])),
               **test_stats[s]}
        run_matcher = use_matcher and (
            s[0] == "all_pairs" or s in selected
            or (s[0] not in MULTIPASS_METHODS and row["fraction"] <= cfg.max_matcher_fraction))
        if run_matcher:
            train_cand = decode(candidates(train, s).filtered, train.n)
            test_cand = decode(candidates(test, s).filtered, test.n)
            matcher = Matcher(cfg.matcher, forbid_same_shop=cfg.same_shop_filter, seed=seed)
            matcher.fit(train.featurizer, train_cand, train.gold)
            # Fresh featurizer: the timing must not profit from features cached by other settings.
            start = time.perf_counter()
            predicted = matcher.predict(PairFeaturizer(test.views), test_cand)
            row["match_seconds"] = time.perf_counter() - start
            row["total_seconds"] = row["lsh_seconds"] + row["filter_seconds"] + row["match_seconds"]
            row["matcher_threshold"] = matcher.threshold
            row.update(classification_metrics(predicted, test.gold))
        rows_out.append(row)
    return rows_out


def run_bootstrap(products: Sequence[Product], cfg: Config, b: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed + b)
    train_idx, test_idx = bootstrap_split(len(products), rng)
    train_products = [products[i] for i in train_idx]
    test_products = [products[i] for i in test_idx]
    train_views, test_views = build_views(train_products), build_views(test_products)
    rows: List[Dict] = []
    for h in range(cfg.hash_seeds):
        hash_seed = seed * 100_000 + b * 1_000 + h * 10
        rows += _run_hash_seed(train_products, test_products, train_views, test_views, cfg, b, h,
                               hash_seed, seed, with_reference=cfg.all_pairs_reference and h == 0)
    return rows
