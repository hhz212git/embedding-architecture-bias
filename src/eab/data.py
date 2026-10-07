"""Dataset loaders.

Every loader returns a DataFrame with a standard schema:

    item_id, title, category, and optionally price, stars, reviews, image_url

Column names in scraped Kaggle datasets drift between versions, so each loader
maps known aliases and fails loudly, listing the real columns, if a required
field is missing. Fix by adding an alias here rather than renaming upstream.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = ("item_id", "title", "category")

AMAZON_UK_ALIASES: dict[str, list[str]] = {
    "item_id": ["asin", "item_id", "id"],
    "title": ["title", "product_title", "name"],
    "category": ["categoryName", "category", "category_name"],
    "price": ["price"],
    "stars": ["stars", "rating"],
    "reviews": ["reviews", "review_count", "reviews_count"],
    "image_url": ["imgUrl", "image_url", "img_url"],
}


def normalize_columns(df: pd.DataFrame, aliases: dict[str, list[str]], source: str) -> pd.DataFrame:
    rename: dict[str, str] = {}
    for std, candidates in aliases.items():
        for c in candidates:
            if c in df.columns:
                rename[c] = std
                break
    missing = [r for r in REQUIRED if r not in rename.values()]
    if missing:
        raise KeyError(
            f"{source}: no column found for {missing}. Columns present: {list(df.columns)}. "
            "Add an alias in eab/data.py."
        )
    out = df[list(rename)].rename(columns=rename)
    out["item_id"] = out["item_id"].astype(str)
    out["title"] = out["title"].astype(str).str.strip()
    out["category"] = out["category"].astype(str).str.strip()
    return out


def _resolve_csv(path: Path) -> Path:
    """Accept a CSV path or a directory (picks its largest CSV)."""
    if path.is_dir():
        csvs = sorted(path.glob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV files in {path}")
        return max(csvs, key=lambda p: p.stat().st_size)
    return path


def load_amazon_uk(path: str | Path) -> pd.DataFrame:
    """Kaggle: asaniczka/amazon-uk-products-dataset-2023 (~2.2M listings, Oct 2023)."""
    csv = _resolve_csv(Path(path))
    df = pd.read_csv(csv, low_memory=False)
    return normalize_columns(df, AMAZON_UK_ALIASES, csv.name)


def load_abo(path: str | Path) -> pd.DataFrame:
    """Amazon Berkeley Objects listings + image paths, for the CLIP/SigLIP arm.

    Stretch goal. Needs: item_id, title (English item_name), category
    (product_type), image_path. Not implemented yet.
    """
    raise NotImplementedError("ABO loader is a stretch goal; see README roadmap.")


def read_table(path: str | Path) -> pd.DataFrame:
    """Read an interim CSV with item_id kept as a string."""
    return pd.read_csv(path, dtype={"item_id": str})
