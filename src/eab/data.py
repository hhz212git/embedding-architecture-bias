"""Dataset loaders.

Every loader returns a DataFrame with a standard schema:

    item_id, title, category, and optionally price, stars, reviews, image_url

Column names in scraped Kaggle datasets drift between versions, so each loader
maps known aliases and fails loudly, listing the real columns, if a required
field is missing. Fix by adding an alias here rather than renaming upstream.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from . import paths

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


# The three stores used by country2.py: same scraper, same months (September-October 2023).
MARKETS: dict[str, dict[str, str]] = {
    "UK": {"folder": "amazon_uk", "kaggle": "asaniczka/amazon-uk-products-dataset-2023", "home": "UK"},
    "US": {"folder": "amazon_us", "kaggle": "asaniczka/amazon-products-dataset-2023-1-4m-products", "home": "USA"},
    "CA": {"folder": "amazon_ca", "kaggle": "asaniczka/amazon-canada-products-2023-2-1m-products", "home": "Canada"},
}


def market_ready(market: str) -> bool:
    folder = paths.raw_dir() / MARKETS[market]["folder"]
    return folder.is_dir() and any(folder.glob("*.csv"))


def load_market(market: str, path: str | Path | None = None) -> pd.DataFrame:
    """One Amazon store's listings: item_id, title, category, stars, reviews (standard schema).

    The US file keeps its category names in a second CSV, joined here on category_id. Titles
    are unescaped ("&amp;" -> "&") and their whitespace collapsed.
    """
    folder = Path(path) if path else paths.raw_dir() / MARKETS[market]["folder"]
    if not folder.is_dir() or not any(folder.glob("*.csv")):
        raise FileNotFoundError(f"No Amazon {market} data in {folder}. "
                                f"Run: python scripts/download_data.py --market {market.lower()}")
    csv = _resolve_csv(folder)
    wanted = {c for cs in AMAZON_UK_ALIASES.values() for c in cs} | {"category_id"}
    wanted -= set(AMAZON_UK_ALIASES["image_url"])
    df = pd.read_csv(csv, usecols=lambda c: c in wanted, low_memory=False)
    if "category_id" in df and not set(AMAZON_UK_ALIASES["category"]) & set(df.columns):
        lookups = [f for f in sorted(folder.glob("*.csv")) if f != csv and "categor" in f.name.lower()]
        if not lookups:
            raise FileNotFoundError(f"{csv.name} has category ids only; its categories CSV is missing from {folder}")
        names = pd.read_csv(lookups[0])
        df["category_name"] = df["category_id"].map(dict(zip(names["id"], names["category_name"])))
    df = df.dropna(subset=["title"])
    out = normalize_columns(df, AMAZON_UK_ALIASES, csv.name)
    out["title"] = out["title"].map(html.unescape).str.replace(r"\s+", " ", regex=True).str.strip()
    return out


def load_abo(path: str | Path) -> pd.DataFrame:
    """Amazon Berkeley Objects listings + image paths, for the CLIP/SigLIP arm.

    Stretch goal. Needs: item_id, title (English item_name), category
    (product_type), image_path. Not implemented yet.
    """
    raise NotImplementedError("ABO loader is a stretch goal; see README roadmap.")


def read_table(path: str | Path) -> pd.DataFrame:
    """Read an interim CSV with item_id kept as a string."""
    return pd.read_csv(path, dtype={"item_id": str})
