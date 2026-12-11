"""MinHash signatures, banded LSH and multi-pass candidate generation.

Implemented from scratch with numpy (the assignment forbids LSH libraries).
Permutations are simulated with universal hash functions
``h(x) = (a * x + b) mod p`` with ``p`` a prime larger than the vocabulary.
"""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

Pair = Tuple[int, int]
_PRIME = 4_294_967_311  # smallest prime above 2**32; a * x stays below 2**63


def minhash_signatures(token_sets: Sequence[Set[str]], n_hashes: int, seed: int = 0) -> np.ndarray:
    """Return an ``(n_hashes, n_items)`` signature matrix.

    Empty sets get a signature of ``p`` everywhere, so they only collide with
    other empty sets.
    """
    # Token ids follow sorted order: set iteration order of strings changes between
    # Python processes (hash randomisation), which would make runs irreproducible.
    vocab = {t: i for i, t in enumerate(sorted(set().union(*token_sets)))}
    id_sets = [np.fromiter((vocab[t] for t in s), dtype=np.int64, count=len(s))
               for s in token_sets]
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _PRIME, size=(n_hashes, 1), dtype=np.int64)
    b = rng.integers(0, _PRIME, size=(n_hashes, 1), dtype=np.int64)
    sig = np.full((n_hashes, len(token_sets)), _PRIME, dtype=np.int64)
    for j, ids in enumerate(id_sets):
        if ids.size:
            sig[:, j] = ((a * ids[None, :] + b) % _PRIME).min(axis=1)
    return sig


def lsh_candidates(signatures: np.ndarray, rows: int, bands: Optional[int] = None,
                   eligible: Optional[Sequence[bool]] = None) -> Set[Pair]:
    """Banded LSH: items sharing a bucket in at least one band become a candidate pair.

    Uses the first ``bands * rows`` signature rows. Without ``bands``, ``rows``
    must divide the signature length and all rows are used.
    With ``eligible`` (routing), a bucket only yields pairs in which at least one
    item is eligible; other pairs are never generated.
    Pairs are returned as ``(i, j)`` column indices with ``i < j``.
    """
    n_hashes, _ = signatures.shape
    if bands is None:
        if n_hashes % rows:
            raise ValueError(f"rows={rows} does not divide signature length {n_hashes}")
        bands = n_hashes // rows
    if bands * rows > n_hashes:
        raise ValueError(f"{bands} bands x {rows} rows exceed signature length {n_hashes}")
    candidates: Set[Pair] = set()
    for start in range(0, bands * rows, rows):
        buckets: Dict[bytes, List[int]] = defaultdict(list)
        band = np.ascontiguousarray(signatures[start:start + rows].T)
        for j, row in enumerate(band):
            buckets[row.tobytes()].append(j)
        for members in buckets.values():
            if len(members) < 2:
                continue
            if eligible is None:
                candidates.update(itertools.combinations(members, 2))
                continue
            yes = [m for m in members if eligible[m]]
            no = [m for m in members if not eligible[m]]
            candidates.update(itertools.combinations(yes, 2))
            candidates.update((min(x, y), max(x, y)) for x in yes for y in no)
    return candidates


def cross_view_candidates(sig_a: np.ndarray, sig_b: np.ndarray, rows_a: int, rows_b: int,
                          bands: int) -> Set[Pair]:
    """AND across two views inside every band, OR across bands.

    Band ``k`` hashes rows ``k*rows_a ... (k+1)*rows_a`` of view A together with
    rows ``k*rows_b ... (k+1)*rows_b`` of view B, so a pair collides in a band
    with probability ``s_A**rows_a * s_B**rows_b`` and must look similar in BOTH
    views. No candidate set is built per view, so no pairs are generated and
    then thrown away.
    """
    if bands * rows_a > sig_a.shape[0] or bands * rows_b > sig_b.shape[0]:
        raise ValueError("not enough hash functions for this many bands")
    stacked = np.concatenate([
        np.vstack([sig_a[k * rows_a:(k + 1) * rows_a], sig_b[k * rows_b:(k + 1) * rows_b]])
        for k in range(bands)
    ])
    return lsh_candidates(stacked, rows_a + rows_b, bands)


def cross_view_probability(s_a: float, s_b: float, rows_a: int, rows_b: int, bands: int) -> float:
    """Probability that a pair with Jaccard similarities (s_a, s_b) becomes a candidate."""
    return 1.0 - (1.0 - s_a ** rows_a * s_b ** rows_b) ** bands


def lsh_threshold(n_hashes: int, rows: int, bands: Optional[int] = None) -> float:
    """Approximate Jaccard similarity at which the S-curve is steepest: (1/b)^(1/r)."""
    bands = bands if bands is not None else n_hashes // rows
    return (1.0 / bands) ** (1.0 / rows)


def band_setting(n_hashes: int, target: float) -> Tuple[int, int]:
    """(bands, rows) with ``bands * rows <= n_hashes`` whose threshold is closest to ``target``.

    Among settings that are about equally close (within 0.005), the one using
    the most hash functions wins: its S-curve is the steepest.
    """
    options = [(b, r) for r in range(1, n_hashes + 1) for b in range(1, n_hashes // r + 1)]
    best = min(abs(lsh_threshold(0, r, b) - target) for b, r in options)
    close = [(b, r) for b, r in options if abs(lsh_threshold(0, r, b) - target) <= best + 0.005]
    return max(close, key=lambda br: (br[0] * br[1], -abs(lsh_threshold(0, br[1], br[0]) - target)))


def valid_rows(n_hashes: int) -> List[int]:
    return [r for r in range(1, n_hashes + 1) if n_hashes % r == 0]


@dataclass
class Pass:
    """One LSH pass: a representation with its own signature and band setting."""
    name: str
    signatures: np.ndarray
    rows: int

    def candidates(self) -> Set[Pair]:
        return lsh_candidates(self.signatures, self.rows)


def multi_pass_candidates(passes: Iterable[Pass]) -> Set[Pair]:
    """OR-combination of passes: union of their candidate sets."""
    out: Set[Pair] = set()
    for p in passes:
        out |= p.candidates()
    return out
