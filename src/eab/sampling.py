"""Build the working sample from the full catalog.

2.2M listings is far more than we can embed with several models and render
interactively, so we take a stratified sample: a fixed number of products from
each of a set of categories. Curate the category list by hand for contrast
(pass it to scripts/build_sample.py with --categories); random choice is only a
fallback.

Matched gendered pairs are searched for in the full catalog of the chosen
categories and then added to the sample, so the bias analysis is not at the
mercy of what a random draw happens to contain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from .gender import VARIANTS, first_term_position, gender_marker, neutralize, perturb


def clean_titles(df: pd.DataFrame, min_words: int = 2) -> pd.DataFrame:
    out = df.dropna(subset=["title", "category"])
    out = out[out["title"].str.split().str.len() >= min_words]
    key = out["title"].str.lower().str.strip()
    return out.loc[~key.duplicated()].reset_index(drop=True)


def tag_gender(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["gender_marker"] = out["title"].map(gender_marker)
    out["gender_pos"] = out["title"].map(first_term_position)
    return out


def choose_categories(df: pd.DataFrame, n_categories: int = 20, n_per_category: int = 300,
                      seed: int = 0) -> list[str]:
    counts = df["category"].value_counts()
    eligible = counts[counts >= n_per_category].index.to_numpy()
    rng = np.random.default_rng(seed)
    k = min(n_categories, len(eligible))
    return sorted(rng.choice(eligible, size=k, replace=False).tolist())


def stratified_sample(df: pd.DataFrame, categories: list[str], n_per_category: int = 300,
                      seed: int = 0) -> pd.DataFrame:
    sub = df[df["category"].isin(categories)]
    idx: list = []
    for _, g in sub.groupby("category"):
        idx.extend(g.sample(n=min(len(g), n_per_category), random_state=seed).index)
    return sub.loc[idx].reset_index(drop=True)


def find_gendered_pairs(df: pd.DataFrame, min_similarity: float = 0.6, max_per_group: int = 50,
                        max_candidates: int = 5000, group_by: str | None = "category",
                        seed: int = 0) -> pd.DataFrame:
    """Pair feminine-marked items with their most similar masculine-marked item.

    Similarity is TF-IDF cosine on titles with gendered terms removed, so a
    pair is "the same product, marketed to a different gender". If the dataset's
    categories are themselves gendered (e.g. separate men's and women's shoe
    categories), pass group_by=None to search across categories.
    """
    if "gender_marker" not in df:
        df = tag_gender(df)
    g = df[df["gender_marker"].isin(["masculine", "feminine"])]
    groups = g.groupby(group_by) if group_by else [("all", g)]
    found = []
    for name, sub in groups:
        fem = sub[sub["gender_marker"] == "feminine"]
        masc = sub[sub["gender_marker"] == "masculine"]
        if fem.empty or masc.empty:
            continue
        fem = fem.sample(n=min(len(fem), max_candidates), random_state=seed)
        masc = masc.sample(n=min(len(masc), max_candidates), random_state=seed)
        nf, nm = fem["title"].map(neutralize), masc["title"].map(neutralize)
        try:
            vec = TfidfVectorizer(sublinear_tf=True).fit(pd.concat([nf, nm]))
        except ValueError:  # empty vocabulary
            continue
        nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(vec.transform(nm))
        dist, idx = nn.kneighbors(vec.transform(nf))
        cand = pd.DataFrame({
            "group": name,
            "fem_id": fem["item_id"].to_numpy(),
            "masc_id": masc["item_id"].to_numpy()[idx[:, 0]],
            "fem_title": fem["title"].to_numpy(),
            "masc_title": masc["title"].to_numpy()[idx[:, 0]],
            "similarity": 1.0 - dist[:, 0],
        })
        cand = cand[cand["similarity"] >= min_similarity].sort_values("similarity", ascending=False)
        found.append(cand.drop_duplicates("masc_id").head(max_per_group))
    cols = ["group", "fem_id", "masc_id", "fem_title", "masc_title", "similarity"]
    return pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=cols)


def add_pair_items(sample: pd.DataFrame, full: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Append paired items missing from the sample; flag every paired item."""
    pair_ids = set(pairs["fem_id"]) | set(pairs["masc_id"])
    missing = full[full["item_id"].isin(pair_ids - set(sample["item_id"]))]
    out = pd.concat([sample, missing], ignore_index=True)
    out["in_pair"] = out["item_id"].isin(pair_ids)
    return out


def build_perturbations(sample: pd.DataFrame) -> pd.DataFrame:
    """Long table of controlled variants: one row per (item, variant)."""
    rows = []
    for item_id, title in zip(sample["item_id"], sample["title"]):
        p = perturb(title)
        if p is None:
            continue
        rows.extend((item_id, v, p[v]) for v in VARIANTS)
    return pd.DataFrame(rows, columns=["item_id", "variant", "text"])
