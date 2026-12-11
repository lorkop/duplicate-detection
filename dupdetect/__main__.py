"""Command line entry point: ``python -m dupdetect run|plot|report|ablation ...``."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

from .data import DEFAULT_DATA_PATH, load_products
from .experiment import ALL_METHODS, SINGLE_PASS_METHODS, Config, run_bootstrap

# Filter settings compared by the ablation: (same shop, brand, size tolerance)
ABLATION = {
    "none": (False, False, None),
    "shop": (True, False, None),
    "shop+brand": (True, True, None),
    "shop+brand+size": (True, True, 1.5),
}


def _config(args: argparse.Namespace) -> Config:
    cfg = Config(
        n_hashes=args.n_hashes, q=args.q, max_df=args.max_df,
        same_shop_filter=not args.keep_same_shop, brand_filter=not args.keep_brand_conflicts,
        size_tolerance=None if args.size_tolerance < 0 else args.size_tolerance,
        matcher=None if args.matcher == "none" else args.matcher,
        max_matcher_fraction=args.max_matcher_fraction,
        all_pairs_reference=not args.no_all_pairs, methods=args.methods,
        hash_seeds=args.hash_seeds, matcher_hash_seeds=args.matcher_hash_seeds,
    )
    if args.thresholds:
        cfg.thresholds = args.thresholds
    if args.multipass_thresholds:
        cfg.multipass_thresholds = args.multipass_thresholds
    return cfg


def _bootstraps(products, cfg: Config, args: argparse.Namespace, tag: Dict = None) -> List[Dict]:
    """Run the bootstraps, saving each to its own CSV so a crash or sleep loses at most one.

    With ``--resume``, bootstraps whose file already exists are read back instead of rerun.
    """
    parts = args.out.parent / (args.out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    label = "_".join(f"{v}" for v in (tag or {}).values())
    rows = []
    for b in range(args.bootstraps):
        part = parts / f"{label + '_' if label else ''}b{b:03d}.csv"
        if args.resume and part.exists():
            with open(part, newline="") as fh:
                rows.extend(csv.DictReader(fh))
            print(f"{label} bootstrap {b + 1}/{args.bootstraps}: resumed from {part}", file=sys.stderr)
            continue
        start = time.perf_counter()
        new = [{**(tag or {}), **r} for r in run_bootstrap(products, cfg, b, args.seed)]
        _write(new, part, quiet=True)
        rows.extend(new)
        print(f"{label} bootstrap {b + 1}/{args.bootstraps} done in "
              f"{time.perf_counter() - start:.1f}s", file=sys.stderr, flush=True)
    return rows


def _write(rows: List[Dict], path: Path, quiet: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if not quiet:
        print(f"wrote {len(rows)} rows to {path}", file=sys.stderr)


def _run(args: argparse.Namespace) -> None:
    _write(_bootstraps(load_products(args.data), _config(args), args), args.out)


def _ablation(args: argparse.Namespace) -> None:
    from .analysis import ablation_report, load
    products = load_products(args.data)
    base = replace(_config(args), methods=("concat",), all_pairs_reference=False)
    rows = []
    for name, (shop, brand, size) in ABLATION.items():
        cfg = replace(base, same_shop_filter=shop, brand_filter=brand, size_tolerance=size)
        rows += _bootstraps(products, cfg, args, tag={"filters": name})
    _write(rows, args.out)
    text = ablation_report(load(args.out))
    args.out.with_suffix(".md").write_text(text)
    print(text)


def _plot(args: argparse.Namespace) -> None:
    from .plots import plot_results  # matplotlib only needed here
    for path in plot_results(args.results, args.outdir, xmax=args.xmax, logx=args.logx):
        print(path)


def _report(args: argparse.Namespace) -> None:
    from .analysis import load, report
    text = report(load(args.results), budgets=args.budgets)
    out = args.out or args.results.with_name(args.results.stem + "_report.md")
    out.write_text(text)
    print(text)
    print(f"(written to {out})", file=sys.stderr)


def _add_run_options(p: argparse.ArgumentParser, out: str) -> None:
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--out", type=Path, default=Path(out))
    p.add_argument("--bootstraps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-hashes", type=int, default=240, help="hash functions per view in multi-view methods; single passes get twice as many")
    p.add_argument("--thresholds", type=float, nargs="+", help="LSH thresholds swept by single passes")
    p.add_argument("--multipass-thresholds", type=float, nargs="+",
                   help="thresholds per pass for the multi-pass grid")
    p.add_argument("--q", type=int, default=5, help="character q-gram length for the title pass")
    p.add_argument("--max-df", type=float, default=0.5, help="prune q-grams more frequent than this")
    p.add_argument("--keep-same-shop", action="store_true", help="do not filter same-shop pairs")
    p.add_argument("--keep-brand-conflicts", action="store_true")
    p.add_argument("--size-tolerance", type=float, default=1.5, help="negative disables the size filter")
    p.add_argument("--matcher", choices=["logreg", "gbt", "none"], default="logreg")
    p.add_argument("--max-matcher-fraction", type=float, default=0.1,
                   help="single-pass settings above this fraction skip the matcher")
    p.add_argument("--no-all-pairs", action="store_true", help="skip the no-LSH reference run")
    p.add_argument("--hash-seeds", type=int, default=1,
                   help="independent sets of hash functions per bootstrap (averaged)")
    p.add_argument("--matcher-hash-seeds", type=int, default=1,
                   help="run the matcher for this many of the hash seeds")
    p.add_argument("--resume", action="store_true",
                   help="reuse bootstraps already saved next to --out (<out>_parts/)")
    p.add_argument("--methods", nargs="+", default=list(SINGLE_PASS_METHODS) + ["multipass"],
                   choices=list(ALL_METHODS))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m dupdetect")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="bootstrap evaluation, writes a CSV")
    _add_run_options(run, "results/results.csv")
    run.set_defaults(func=_run)

    abl = sub.add_parser("ablation", help="multi-pass with each combination of cheap filters")
    _add_run_options(abl, "results/ablation.csv")
    abl.set_defaults(func=_ablation)

    plot = sub.add_parser("plot", help="PQ / PC / F1* / F1 against fraction of comparisons")
    plot.add_argument("results", type=Path, nargs="?", default=Path("results/results.csv"))
    plot.add_argument("--outdir", type=Path, default=Path("results/figures"))
    plot.add_argument("--xmax", type=float, default=None, help="limit the x axis")
    plot.add_argument("--logx", action="store_true", help="log-scale x axis (files get a _log suffix)")
    plot.set_defaults(func=_plot)

    rep = sub.add_parser("report", help="budget tables and paired comparisons (markdown)")
    rep.add_argument("results", type=Path, nargs="?", default=Path("results/results.csv"))
    rep.add_argument("--budgets", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05, 0.1])
    rep.add_argument("--out", type=Path, default=None)
    rep.set_defaults(func=_report)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
