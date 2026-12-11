import numpy as np
import pytest

from dupdetect.data import Product, clean_title
from dupdetect.experiment import bootstrap_split
from dupdetect.lsh import lsh_candidates, lsh_threshold, minhash_signatures, multi_pass_candidates, Pass
from dupdetect.matcher import cluster_pairs
from dupdetect.metrics import classification_metrics, gold_pairs, lsh_metrics
from dupdetect.representations import (attributes_from_features, build_views, code_tokens,
                                       title_qgrams)


def test_minhash_estimates_jaccard():
    a = {f"t{i}" for i in range(100)}
    b = {f"t{i}" for i in range(50, 150)}  # Jaccard = 50 / 150
    sig = minhash_signatures([a, b], n_hashes=2000, seed=1)
    estimate = np.mean(sig[:, 0] == sig[:, 1])
    assert estimate == pytest.approx(1 / 3, abs=0.04)


def test_identical_sets_always_collide_and_disjoint_never():
    sets = [{"x", "y"}, {"x", "y"}, {"p", "q"}]
    sig = minhash_signatures(sets, n_hashes=60, seed=0)
    assert lsh_candidates(sig, rows=5) == {(0, 1)}


def test_multi_pass_is_union():
    sig1 = minhash_signatures([{"a"}, {"a"}, {"b"}], 10)
    sig2 = minhash_signatures([{"c"}, {"d"}, {"d"}], 10)
    assert multi_pass_candidates([Pass("1", sig1, 5), Pass("2", sig2, 5)]) == {(0, 1), (1, 2)}


def test_threshold_and_bad_rows():
    assert lsh_threshold(100, 5) == pytest.approx((1 / 20) ** (1 / 5))
    with pytest.raises(ValueError):
        lsh_candidates(np.zeros((10, 3), dtype=np.int64), rows=3)


def test_title_cleaning_and_codes():
    title = 'Newegg.com - Sharp Aquos 70" Class (69.5" Diagonal) 1080p 120Hz LED-LCD HDTV - LC-70LE550U'
    cleaned = clean_title(title)
    assert "newegg" not in cleaned and "70inch" in cleaned and "120hz" in cleaned
    assert "lc70le550u" in code_tokens(title)
    assert "1080p" not in code_tokens(title)


def test_attribute_mapping_across_shops():
    bestbuy = attributes_from_features({"Screen Size Class": '46"', "Screen Refresh Rate": "120Hz",
                                        "Maximum Resolution": "1920 x 1080"})
    newegg = attributes_from_features({"Screen Size": '46" Class (45.9" Diag.)', "Refresh Rate": "TruMotion 120Hz",
                                       "Recommended Resolution": "1080p", "Brand": "LG"})
    for key in ("size", "refresh", "vres"):
        assert bestbuy[key] == newegg[key]
    assert newegg["brand"] == "lg"


def _product(i, shop, title, model):
    return Product(idx=i, shop=shop, title=title, features={}, model_id=model)


def test_metrics_and_gold():
    prods = [_product(0, "a", "x", "M1"), _product(1, "b", "x", "M1"), _product(2, "c", "y", "M2")]
    gold = gold_pairs(prods)
    assert gold == {(0, 1)}
    m = lsh_metrics({(0, 1), (0, 2)}, gold, 3)
    assert (m["PQ"], m["PC"], m["fraction"]) == (0.5, 1.0, 2 / 3)
    assert classification_metrics({(0, 1)}, gold)["F1"] == 1.0


def test_cluster_respects_shop_constraint():
    prods = [_product(0, "a", "t", "M"), _product(1, "b", "t", "M"), _product(2, "a", "t", "M")]
    views = build_views(prods, brands=set())
    pairs = cluster_pairs(views, [(0.9, (0, 1)), (0.8, (1, 2))], threshold=0.5)
    assert pairs == {(0, 1)}  # 2 cannot join: shop "a" already in the cluster


def test_bootstrap_split_partitions():
    train, test = bootstrap_split(1000, np.random.default_rng(0))
    assert not set(train) & set(test) and len(train) + len(test) == 1000
    assert 0.58 < len(train) / 1000 < 0.68


def test_title_qgrams_stay_within_words_and_skip_generic():
    views = build_views([_product(0, "a", "Sharp 60\" LED HDTV LC60LE650U", "M"),
                         _product(1, "b", "Sharp LC60LE650U", "M")], brands=set())
    a, b = title_qgrams(views[0], 5), title_qgrams(views[1], 5)
    assert "led" not in a and "hdtv" not in a          # generic words removed
    assert "60inch" not in b and "pled" not in "".join(a)  # no q-gram spans two words
    assert {"sharp", "lc60l", "e650u"} <= a & b


def test_mixed_fractions_are_resolved():
    assert "28.5inch" in clean_title('Philips 29" Class 28-1/2" Diag.')


# --- sweep, selection on training data, paired comparison ----------------------
from dupdetect.analysis import paired_comparison  # noqa: E402
from dupdetect.experiment import decode, encode, select_for_budgets  # noqa: E402
from dupdetect.lsh import band_setting  # noqa: E402


def test_band_setting_hits_target_within_signature():
    for t in (0.05, 0.2, 0.5, 0.8, 0.95):
        b, r = band_setting(240, t)
        assert b * r <= 240 and abs(lsh_threshold(0, r, b) - t) < 0.02


def test_lsh_uses_signature_prefix():
    sig = minhash_signatures([{"x"}, {"x"}, {"y"}], 50)
    sig[10:, 2] = sig[10:, 0]  # item 2 agrees with item 0 only after row 10
    assert lsh_candidates(sig, rows=5, bands=2) == {(0, 1)}
    with pytest.raises(ValueError):
        lsh_candidates(sig, rows=10, bands=6)


def test_encode_decode_roundtrip():
    pairs = {(0, 5), (2, 3), (4, 9)}
    codes = encode(pairs, 10)
    assert list(codes) == sorted(codes) and decode(codes, 10) == pairs


def test_selection_uses_training_numbers_only():
    train = {("m", 0.1, None): {"fraction": 0.20, "PC": 0.99},
             ("m", 0.5, None): {"fraction": 0.04, "PC": 0.90},
             ("m", 0.6, None): {"fraction": 0.03, "PC": 0.90},
             ("m", 0.9, None): {"fraction": 0.001, "PC": 0.30}}
    chosen = select_for_budgets(train, [0.01, 0.05, 0.25])
    assert chosen == {("m", 0.9, None): [0.01], ("m", 0.6, None): [0.05], ("m", 0.1, None): [0.25]}


def test_paired_comparison_counts_wins():
    rows = []
    for b in range(5):
        rows.append({"bootstrap": b, "method": "a", "selected_budgets": [0.01], "PC": 0.8 + 0.01 * b})
        rows.append({"bootstrap": b, "method": "c", "selected_budgets": [0.01], "PC": 0.7})
    c = paired_comparison(rows, "a", "c", "PC", 0.01)
    assert c["wins"] == 5 and c["losses"] == 0 and c["ci_low"] > 0 and c["mean_diff"] == pytest.approx(0.12)


def test_routed_lsh_only_pairs_eligible_items():
    sig = minhash_signatures([{"x"}] * 4, 10)  # everything collides
    pairs = lsh_candidates(sig, rows=5, eligible=[False, True, False, False])
    assert pairs == {(0, 1), (1, 2), (1, 3)}


def test_cross_view_bands_require_agreement_in_both_views():
    from dupdetect.lsh import cross_view_candidates
    sig_a = minhash_signatures([{"x"}, {"x"}, {"x"}], 20, seed=1)   # A: all identical
    sig_b = minhash_signatures([{"p"}, {"p"}, {"q"}], 20, seed=2)   # B: only 0 and 1 agree
    assert cross_view_candidates(sig_a, sig_b, rows_a=2, rows_b=2, bands=5) == {(0, 1)}


def test_minhash_is_reproducible_across_processes():
    import subprocess
    import sys
    code = ("from dupdetect.lsh import minhash_signatures;"
            "print(minhash_signatures([{'alpha','beta','gamma'},{'delta','beta'}], 8, seed=3).tolist())")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={"PYTHONHASHSEED": str(h)}, cwd=".").stdout for h in (1, 2, 3)}
    assert len(outs) == 1 and outs != {""}


def test_msmp_plus_model_words_follow_the_paper():
    from dupdetect.representations import msmp_plus_model_words
    a = Product(0, "s1", 'Sharp 60" LED HDTV LC-60LE650U', {"Weight": "20.8 lbs", "Model": "LC-60LE650U"}, "M")
    b = Product(1, "s2", "Sharp Aquos TV", {"Weight": "20.8lbs", "Part": "LC-60LE650U", "Res": "1920 x 1080"}, "M")
    wa, wb = msmp_plus_model_words([a, b])
    assert "t:lc-60le650u" in wa and "t:60inch" in wa
    assert "t:lc-60le650u" in wb            # title model word found in b's values (Algorithm 1)
    assert "v:20.8" in wb and "v:20.8" not in wa  # whole-value match only: "20.8 lbs" has a space
    assert not any(w.startswith("v:19") for w in wb)  # "1920 x 1080" is not one value model word
