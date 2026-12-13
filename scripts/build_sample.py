"""Stage 1 (CPU): draw the working sample, find gendered pairs, build perturbations."""

import argparse
import json
from pathlib import Path

from eab import paths, pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, help="CSV or folder (default: <data root>/raw/amazon_uk)")
    ap.add_argument("--categories", type=Path, help="text file, one category per line (# comments ok)")
    ap.add_argument("--n-categories", type=int, default=20, help="random pick if --categories not given")
    ap.add_argument("--n-per-category", type=int, default=300)
    ap.add_argument("--pair-threshold", type=float, default=0.6)
    ap.add_argument("--max-pairs-per-group", type=int, default=50)
    ap.add_argument("--pairs-across-categories", action="store_true",
                    help="search gendered pairs across categories (use if categories are themselves gendered)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths.load_env()

    cats = None
    if a.categories:
        lines = a.categories.read_text().splitlines()
        cats = [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]
        if not cats:
            raise SystemExit(f"{a.categories} lists no categories (only comments or blank lines).")

    stats = pipeline.build_sample(
        a.raw or paths.raw_dir() / "amazon_uk", categories=cats, n_categories=a.n_categories,
        n_per_category=a.n_per_category, seed=a.seed, pair_threshold=a.pair_threshold,
        max_pairs_per_group=a.max_pairs_per_group,
        pair_group_by=None if a.pairs_across_categories else "category",
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
