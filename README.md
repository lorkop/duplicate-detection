# Scalable Product Duplicate Detection with LSH over Two Product Views

Finds descriptions of the same television across four webshops (Amazon,
Newegg, Best Buy, TheNerds) while comparing only a small fraction of all
product pairs. Locality-Sensitive Hashing (LSH), implemented from scratch,
selects candidate pairs; a lightweight classifier decides which candidates are
duplicates.

The method extends the MSMP+ line of work (Hartveld et al., CAiSE 2018) by
replacing its model words with two other product representations, built from
well-known techniques (character q-grams and attribute normalisation) and
hashed together in one LSH pass:

| View | Representation | Role |
|------|----------------|------|
| A | character q-grams (q = 5) taken within each word of the cleaned title; generic category words (`hdtv`, `led`, `class`, ...) and q-grams in more than half of the products removed | matches model codes written slightly differently, without extracting model words |
| B | normalised `attribute=value` tokens (brand, size, refresh rate, resolution, panel, HDMI, USB, aspect ratio, VESA), keys mapped across shops, gaps filled from the title | covers products whose title carries no model code |

The main method (`concat`) MinHashes the union of A's and B's tokens. Four ways
of keeping the views apart were also evaluated and are kept in the code as
alternatives: separate passes combined with OR (`multipass`), OR with Pass B
restricted to products without a model code (`multipass_routed`), AND of the
views (`multipass_and`), and bands mixing rows of both signatures
(`crossband`). None did significantly better than the single combined pass.

## Main results

Test set, 20 bootstraps × 3 hash-function sets, 480 hash functions for every
method, settings chosen on training data (full tables via `python -m dupdetect report`):

| Pair completeness at | ≤ 0.5% | ≤ 1% | ≤ 2% | ≤ 5% | ≤ 10% of comparisons |
|---|---|---|---|---|---|
| `concat` (main method) | 0.70 | 0.81 | 0.90 | 0.95 | 0.98 |
| `model_words_strong` | 0.24 | 0.31 | 0.43 | 0.58 | 0.70 |
| `model_words` (MSMP+ as published) | 0.09 | 0.15 | 0.24 | 0.43 | 0.60 |

After the matcher, `concat` reaches F1 = 0.668 at 5% of the comparisons, the
same as matching all filtered pairs (0.662).

## Pipeline

1. **Representations** (`dupdetect/representations.py`): titles are cleaned
   (shop names removed, `46"`/`46-Inch`/`46 inches` unified, `28-1/2"` →
   `28.5inch`, punctuation dropped) and key-value pairs are mapped to canonical
   attributes.
2. **MinHash + banded LSH** (`dupdetect/lsh.py`): signatures from universal
   hash functions `(a·x + b) mod p`. Every method gets the same budget of 480
   hash functions: a single pass uses all 480, the multi-view methods 240 per view.
   For a target threshold *t*, `b` bands of `r` rows are taken from the first
   `b·r` hash functions so that `(1/b)^(1/r) ≈ t`. A pair is a candidate if it
   shares a bucket in any band.
3. **Cheap filters** (`dupdetect/metrics.py`): candidates from the same shop,
   with conflicting brands, or with screen sizes more than 1.5" apart are
   discarded before any similarity is computed. As in MSMP/MSMP+, the filters
   are part of the matcher: comparisons are counted on the raw LSH candidates.
4. **Matcher** (`dupdetect/matcher.py`): logistic regression on pair features
   (title q-gram and token Jaccard, model-code match, attribute agreement),
   trained on the training bootstrap's candidate pairs. Pairs above a threshold
   tuned for F1 are clustered greedily so that a cluster never holds two
   products of one shop.
5. **Evaluation** (`dupdetect/experiment.py`, `dupdetect/analysis.py`): see below.

Product model IDs are read **only** to build the gold pairs for training and
evaluation (`metrics.gold_pairs`). Nothing in steps 1–4 uses them.

## Evaluation protocol

* **Bootstraps**: sample *n* products with replacement; the unique draws
  (about 63%) train, the out-of-bag rest (about 600 products, 55 duplicate
  pairs) test.
* **Sweep**: single passes over t = 0.025…0.975; the multi-view variants over
  grids of their parameters.
* **Settings chosen on training data**: for each method and **budget** (a
  maximum fraction of comparisons), the setting with the highest training PC
  within the budget is chosen, then evaluated on test. A method with many
  settings (e.g. 644 for `crossband`) therefore gains nothing from picking its
  best setting on the test data.
* **Hash noise**: on test sets this small, the choice of hash functions alone
  moves PC by up to 0.1. Each bootstrap is run with several independent sets of
  hash functions (`--hash-seeds`); results are averaged over them within the
  bootstrap. The matcher runs for the first seed(s) only (`--matcher-hash-seeds`).
* **Paired comparison** (`report`): each method against the main method over
  the bootstraps: mean difference, 95% t-interval, wins/losses, Wilcoxon
  signed-rank p.
* **Timing**: per setting, MinHash + banding, filters and matcher wall-clock
  seconds on the test split, against matching all pairs without LSH.
* **Reproducibility**: token ids are assigned in sorted order, so results do
  not depend on Python's per-process string hashing.

### Methods compared

| Name | What it is |
|------|------------|
| `concat` | **main method**: one pass over A's and B's tokens together |
| `title_qgrams`, `attributes` | view A alone, view B alone |
| `multipass`, `multipass_routed`, `multipass_and`, `crossband` | the multi-view alternatives described above |
| `model_words` | **baseline**: MSMP+ representation as published (paper's cleaning, title model words, title model words found in values, whole-value numeric model words) |
| `model_words_strong` | **stronger baseline**: MSMP+-style model words after our title cleaning, numeric parts of every value word. Not published; it performs better than the reimplementation as published, so our method is also compared against it |
| `all_pairs` | no LSH: every filtered pair goes to the matcher (reference) |

## Code structure

```
dupdetect/
  data.py             loading the JSON, string normalisation
  representations.py  attribute extraction, token sets for each view, model-word baselines
  lsh.py              MinHash signatures, banded LSH, cross-view bands
  metrics.py          gold pairs, cheap pair filters, PQ / PC / F1* / F1
  matcher.py          pair features, classifier, constrained clustering
  experiment.py       bootstrap loop, sweeps, setting selection on training data, timing
  analysis.py         budget tables, paired comparisons, timing and ablation tables
  plots.py            figures against fraction of comparisons
  __main__.py         command line interface
tests/test_core.py    unit tests
scripts/tune_pass_a.py  how view A was chosen (training data only)
scripts/failure_analysis.py  where the duplicates are lost: LSH, filters or classifier
```

### How view A was tuned

`scripts/tune_pass_a.py` ranks the training pairs of four bootstraps (seeds
1000–1003, disjoint from the evaluation seed 42) by exact Jaccard similarity
under each candidate representation, and reports pair completeness when only
the top 0.5–10% of pairs are compared. At 1% of comparisons:

| View A variant | PC |
|---|---|
| q-grams over the whole title (first version) | 0.32 |
| q-grams within each word | 0.76 |
| ... and generic category words removed (chosen; q = 5) | 0.87 |
| ... words in more than 5% of titles removed (instead of the list) | 0.65 |

The multi-view alternatives were also developed on separate seeds (7) before
the final evaluation on seed 42.

## Usage

Python 3.9 or newer. Put the data set at `data/TVs-all-merged.json` (the
`data/` folder is not committed).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                      # unit tests

# final evaluation (about 4.5 minutes per bootstrap with 3 hash seeds)
.venv/bin/python -m dupdetect run --bootstraps 20 --hash-seeds 3 \
    --methods model_words model_words_strong title_qgrams attributes concat multipass crossband \
    --out results/final.csv
.venv/bin/python -m dupdetect report results/final.csv          # -> results/final_report.md
.venv/bin/python -m dupdetect plot results/final.csv --outdir results/figures --xmax 0.1
.venv/bin/python -m dupdetect plot results/final.csv --outdir results/figures --logx

# filter ablation on the main method: none, shop, shop+brand, shop+brand+size
.venv/bin/python -m dupdetect ablation --bootstraps 10 --out results/final_ablation.csv

# failure analysis of the main method at 1% and 5% of the comparisons (about 3 minutes)
.venv/bin/python scripts/failure_analysis.py --bootstraps 20
```

Each bootstrap is saved to `<out>_parts/` as soon as it finishes; after an
interruption, rerun the same command with `--resume` to continue.

Useful options for `run` (see `python -m dupdetect run --help`):

| Option | Effect |
|--------|--------|
| `--matcher none` | LSH metrics only (much faster) |
| `--hash-seeds 3 --matcher-hash-seeds 1` | independent hash-function sets per bootstrap; how many get the matcher |
| `--resume` | continue an interrupted run |
| `--keep-same-shop --keep-brand-conflicts --size-tolerance -1` | disable the cheap filters |
| `--n-hashes 240` | hash functions per view in multi-view methods; single passes get twice as many |
| `--thresholds ...`, `--multipass-thresholds ...` | LSH thresholds to sweep |
| `--q 5 --max-df 0.5` | q-gram length and frequent-q-gram pruning for view A |
| `--methods ...` | which methods to run |
| `--max-matcher-fraction 0.1` | single-pass settings above this fraction skip the matcher |

The results CSV has one row per bootstrap × hash seed × method × setting, with
test metrics, timings, the training fraction and PC, and `selected_budgets`
(the budgets for which the setting was chosen on training data). `plot`
averages over bootstraps and writes `pq`, `pc`, `f1_star` and `f1` figures
(PDF for print, PNG for viewing) plus `overview.png`; `--logx` writes
log-scale versions. Single passes are drawn per threshold; multi-view methods
follow their training-selected settings over a faint scatter of their grid.

## Data set facts worth knowing

* 1,624 products, 1,317,876 possible pairs, 399 duplicate pairs.
* 12 duplicate pairs lie within a single shop. The same-shop filter and the
  shop constraint in clustering therefore cap recall at about 97%.
* The cheap filters alone remove about 98% of all pairs, which makes the
  matcher fast even on all pairs. On this data set LSH's wall-clock saving is
  therefore modest; it grows with a more expensive matcher (such as MSM) and
  with more products.
