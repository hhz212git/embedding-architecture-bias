"""Help curate --categories: item count and share of single-gender titles per category."""

import argparse
from pathlib import Path

from eab import paths
from eab.data import load_amazon_uk
from eab.sampling import clean_titles, tag_gender


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, help="CSV or folder (default: <data root>/raw/amazon_uk)")
    ap.add_argument("--top", type=int, default=60)
    a = ap.parse_args()
    paths.load_env()

    df = tag_gender(clean_titles(load_amazon_uk(a.raw or paths.raw_dir() / "amazon_uk")))
    single = df["gender_marker"].isin(["masculine", "feminine"])
    table = (df.assign(single=single).groupby("category")
               .agg(items=("item_id", "size"), gendered_share=("single", "mean"))
               .sort_values("items", ascending=False))
    out = paths.interim_dir() / "categories.csv"
    table.to_csv(out)
    print(table.head(a.top).round(3).to_string())
    print(f"\n{len(table)} categories; full table written to {out}")


if __name__ == "__main__":
    main()
