"""Shared machinery for the gendered-word studies (swap.py, move.py).

Every product title in the sample with exactly one gendered term gets controlled
variants (gender.perturb): the term swapped ("Men's" -> "Women's"), moved to the front,
moved to the end, and swapped at the front and at the end. Each variant differs from
its partner in one thing only. For each model and title:

  swap        1 - cos(title as listed, the same title with the term swapped)
  swap_front  the same swap, with the term moved to the front in both versions
  swap_end    the same swap, with the term at the end in both versions
  move        1 - cos(term at the front, term at the end): the same words, one in a new place

Each is divided by the model's typical distance between two random products
(1 - mean cosine of random pairs). A value of 0.05 means the edit moved the title 5% as
far as the gap between two unrelated products. That makes models comparable; raw cosine
distances are not, because some models crowd every embedding together.

Tables are plain DataFrames. The chart_* functions need Altair.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from . import paths
from .data import read_table
from .encoders import REGISTRY, default_models
from .gender import find_terms
from .io import load_matrix, matrix_exists
from .metrics import anisotropy, rowwise_cosine

OPPOSITE = {"masculine": "feminine", "feminine": "masculine"}
SHIFTS = ("swap", "swap_front", "swap_end", "move")
VARIANTS = ("swap", "front", "end", "swap_front", "swap_end")
FAMILY_COLORS = {"lexical": "#8A8A8A", "bidirectional": "#2B6CB0", "causal": "#C05621", "multimodal": "#2F855A"}
GENDER_COLORS = {"masculine": "#2B6CB0", "feminine": "#B83280"}


@dataclass
class StudyData:
    sample: pd.DataFrame  # every product in the sample, row-aligned with X
    items: pd.DataFrame   # one row per tested title, with the texts of its variants
    X: dict               # model -> product embeddings (rows = sample)
    V: dict               # model -> {"title" | variant: embeddings, rows = items}
    typical: dict         # model -> typical distance between two random products
    models: list


def _term(title: str) -> str | None:
    ms = find_terms(title, include_unisex=False)
    return ms[0].group(0).lower().replace("’", "'") if ms else None


def load(data_root: str | Path | None = None, models: list[str] | None = None) -> StudyData:
    """Read the sample, the controlled variants and each model's embeddings from the data root."""
    root = Path(data_root) if data_root else paths.data_root()
    interim, emb = root / "interim", root / "interim" / "embeddings"
    for name in ("sample.csv", "perturbations.csv"):
        if not (interim / name).exists():
            raise FileNotFoundError(f"No {interim / name}. Run `make sample` (or `make all`) first.")
    sample = read_table(interim / "sample.csv")
    perturb = read_table(interim / "perturbations.csv")

    wanted = models or default_models()
    keys = [k for k in REGISTRY if k in wanted and matrix_exists(emb / k) and matrix_exists(emb / f"{k}__perturb")]
    missing = [m for m in wanted if m not in keys]
    if missing:
        print(f"No embeddings yet for {missing}; run `make embed MODELS=\"{' '.join(missing)}\"`.")
    if not keys:
        raise FileNotFoundError(f"No embeddings in {emb}. Run `make embed` first.")

    row_of = dict(zip(sample["item_id"], range(len(sample))))
    ids = [i for i in pd.unique(perturb["item_id"]) if i in row_of]
    pos = {(i, v): r for r, (i, v) in enumerate(zip(perturb["item_id"], perturb["variant"]))}
    text = {(i, v): t for i, v, t in zip(perturb["item_id"], perturb["variant"], perturb["text"])}

    rows = np.array([row_of[i] for i in ids])
    items = sample.iloc[rows][["item_id", "title", "category", "gender_marker"]].reset_index(drop=True)
    items = items.rename(columns={"gender_marker": "gender"})
    items.insert(1, "row", rows)
    items["term"] = items["title"].map(_term)
    items["n_words"] = items["title"].str.split().str.len()
    for v in VARIANTS:
        items[v if v != "swap" else "swapped"] = [text[(i, v)] for i in ids]

    X, V, typical = {}, {}, {}
    for k in keys:
        Xk, Pk = load_matrix(emb / k), load_matrix(emb / f"{k}__perturb")
        if Xk.shape[0] != len(sample) or Pk.shape[0] != len(perturb):
            raise ValueError(f"[{k}] embeddings don't match the sample; rerun "
                             f"`python scripts/embed.py --model {k} --force`.")
        X[k] = Xk
        V[k] = {"title": Xk[rows]}
        for v in VARIANTS:
            V[k][v] = Pk[[pos[(i, v)] for i in ids]]
        typical[k] = 1.0 - anisotropy(Xk)

    counts = items["gender"].value_counts()
    print(f"{len(items)} titles with one gendered word ({counts.get('masculine', 0)} masculine, "
          f"{counts.get('feminine', 0)} feminine) in {items['category'].nunique()} categories; "
          f"{len(sample):,} products in the sample; models: {', '.join(keys)}")
    return StudyData(sample, items, X, V, typical, keys)


def shifts(D: StudyData) -> pd.DataFrame:
    """Long table: one row per (model, title) with the four scaled shifts."""
    frames = []
    for k in D.models:
        V, t = D.V[k], D.typical[k]

        def dist(a, b):
            d = 1.0 - rowwise_cosine(V[a], V[b]).astype(np.float64)
            d[d < 1e-6] = 0.0  # identical texts up to float32 rounding (TF-IDF under a move)
            return d / t

        f = D.items[["item_id", "category", "gender", "term", "n_words"]].copy()
        f.insert(0, "model", k)
        f["swap"] = dist("title", "swap")
        f["swap_front"] = dist("front", "swap_front")
        f["swap_end"] = dist("end", "swap_end")
        f["move"] = dist("front", "end")
        frames.append(f)
    T = pd.concat(frames, ignore_index=True)
    T["model"] = pd.Categorical(T["model"], categories=D.models, ordered=True)
    return T


# ---------------------------------------------------------------- statistics

def _boot(x: np.ndarray, stat, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = stat(x[rng.integers(0, len(x), size=(n_boot, len(x)))], axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _wilcoxon(d: np.ndarray) -> float:
    from scipy.stats import wilcoxon

    d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) >= 10 else float("nan")


def _wide(T: pd.DataFrame, col: str) -> pd.DataFrame:
    return T.pivot(index="item_id", columns="model", values=col)


def summary(T: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per model: mean and median with 95% bootstrap intervals, and the middle 50% of titles."""
    rows = []
    for k, g in T.groupby("model", observed=True):
        x = g[col].to_numpy()
        mlo, mhi = _boot(x, np.mean, n_boot, seed)
        dlo, dhi = _boot(x, np.median, n_boot, seed)
        rows.append({"model": k, "family": REGISTRY[k].family, "titles": len(x),
                     "mean": x.mean(), "mean_lo": mlo, "mean_hi": mhi,
                     "median": np.median(x), "median_lo": dlo, "median_hi": dhi,
                     "p25": np.percentile(x, 25), "p75": np.percentile(x, 75), "p90": np.percentile(x, 90),
                     "share_zero": float((x == 0).mean())})
    return pd.DataFrame(rows).set_index("model")


def compare_models(T: pd.DataFrame, col: str) -> pd.DataFrame:
    """Paired by title, for every pair of models: who shifts more, and by how much."""
    W = _wide(T, col)
    rows = []
    for a, b in combinations(list(T["model"].cat.categories), 2):
        if a not in W or b not in W:
            continue
        d = (W[a] - W[b]).to_numpy()
        ma, mb = float(np.median(W[a])), float(np.median(W[b]))
        rows.append({"model_a": a, "model_b": b, "share_a_larger": float((d > 0).mean()),
                     "median_a": ma, "median_b": mb,
                     "median_ratio_a_over_b": ma / mb if mb > 0 else float("nan"),
                     "wilcoxon_p": _wilcoxon(d)})
    return pd.DataFrame(rows)


def _stratified_diff(v: np.ndarray, fem: np.ndarray, strata: list[np.ndarray]) -> float:
    """Feminine minus masculine mean within each category, averaged with weights n_f * n_m / n.

    This is the fixed-effects estimate: what a regression of the shift on gender with one
    intercept per category would return.
    """
    num = den = 0.0
    for s in strata:
        f = fem[s]
        nf, nm = f.sum(), (~f).sum()
        w = nf * nm / (nf + nm)
        num += w * (v[s][f].mean() - v[s][~f].mean())
        den += w
    return num / den


def _permuted_diffs(v: np.ndarray, fem: np.ndarray, strata: list[np.ndarray], n_perm: int,
                    rng: np.random.Generator) -> np.ndarray:
    """The same estimate with gender labels shuffled within each category, n_perm times."""
    num = np.zeros(n_perm)
    den = 0.0
    for s in strata:
        vs, f = v[s], fem[s]
        nf, nm = f.sum(), (~f).sum()
        w = nf * nm / (nf + nm)
        fp = f[np.argsort(rng.random((n_perm, len(s))), axis=1)]  # each row: labels in a random order
        num += w * ((vs * fp).sum(axis=1) / nf - (vs * ~fp).sum(axis=1) / nm)
        den += w
    return num / den


def gender_table(T: pd.DataFrame, col: str, n_perm: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Titles with masculine vs. feminine wording: raw medians and means, and the difference within categories.

    `within_cat_diff_fem_minus_masc` compares the two groups inside each category that has
    both, so a category full of women's titles can't pass for a gender effect, and averages
    those differences. `perm_p` shuffles the labels within categories n_perm times.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for k, g in T.groupby("model", observed=True):
        g = g.reset_index(drop=True)
        v, fem = g[col].to_numpy(), (g["gender"] == "feminine").to_numpy()
        both = [c for c, h in g.groupby("category") if h["gender"].nunique() == 2]
        strata = [np.flatnonzero((g["category"] == c).to_numpy()) for c in both]
        row = {"model": k, "n_masc": int((~fem).sum()), "n_fem": int(fem.sum()),
               "median_masc": float(np.median(v[~fem])), "median_fem": float(np.median(v[fem])),
               "mean_masc": float(v[~fem].mean()), "mean_fem": float(v[fem].mean()),
               "categories_with_both": len(both), "titles_in_those": int(sum(len(s) for s in strata))}
        if strata:
            obs = _stratified_diff(v, fem, strata)
            perm = _permuted_diffs(v, fem, strata, n_perm, rng)
            row["within_cat_diff_fem_minus_masc"] = obs
            row["perm_p"] = float((1 + (np.abs(perm) >= abs(obs) - 1e-15).sum()) / (1 + n_perm))
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def by_category(T: pd.DataFrame, col: str, model: str | None = None, by: str = "gender") -> pd.DataFrame:
    """Title counts and median shift by category and `by` (gender, or direction for swaps), for one model."""
    model = model or list(T["model"].cat.categories)[-1]
    g = T[T["model"] == model]
    out = g.pivot_table(index="category", columns=by, values=col, aggfunc=["count", "median"])
    out.columns = [f"{a}: {b}" for a, b in out.columns]
    return out.sort_values(out.columns[0], ascending=False)


def term_table(T: pd.DataFrame, col: str) -> pd.DataFrame:
    """Median shift per gendered term and model, most common terms first."""
    first = T["model"].cat.categories[0]
    n = T[T["model"] == first].groupby(["term", "gender"]).size().rename("titles")
    med = T.pivot_table(index=["term", "gender"], columns="model", values=col, aggfunc="median", observed=True)
    return pd.concat([n, med], axis=1).sort_values("titles", ascending=False)


# ---------------------------------------------------------------- neighbors

def knn(D: StudyData, key: str, a: str, b: str, k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the k nearest products (the title itself excluded) for variants a and b of every title."""
    rows = D.items["row"].to_numpy()
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(D.X[key])

    def nearest(Q):
        _, idx = nn.kneighbors(Q)
        out = np.empty((len(rows), k), dtype=np.int64)
        for i, (row, r) in enumerate(zip(idx, rows)):
            out[i] = row[row != r][:k]
        return out

    return nearest(D.V[key][a]), nearest(D.V[key][b])


def changed_share(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    k = A.shape[1]
    return np.array([1 - len(set(x) & set(y)) / k for x, y in zip(A, B)])


def wording_share(D: StudyData, nbrs: np.ndarray, gender: np.ndarray) -> np.ndarray:
    """Per title: share of its neighbors whose titles carry `gender` wording (one label per title)."""
    marker = D.sample["gender_marker"].to_numpy()
    return (marker[nbrs] == np.asarray(gender)[:, None]).mean(axis=1)


# ---------------------------------------------------------------- titles

def top_titles(D: StudyData, T: pd.DataFrame, model: str, col: str, n: int = 10, largest: bool = True,
               show: tuple = ("title",)) -> pd.DataFrame:
    g = T[T["model"] == model].merge(D.items[["item_id", *[c for c in show if c != "item_id"]]], on="item_id")
    g = g.sort_values(col, ascending=not largest).head(n)
    return g[[*show, "category", "gender", col]].reset_index(drop=True)


def find(D: StudyData, T: pd.DataFrame, text: str, col: str, show: tuple = ("title",)) -> pd.DataFrame:
    """Every tested title containing `text`, with its shift under each model."""
    hit = D.items[D.items["title"].str.contains(text, case=False, regex=False)]
    return hit[["item_id", *show]].join(_wide(T, col), on="item_id").reset_index(drop=True)


# ---------------------------------------------------------------- charts (Altair)

def model_color(alt, models):
    return alt.Color("model:N", sort=list(models), legend=None,
                     scale=alt.Scale(domain=list(models), range=[FAMILY_COLORS[REGISTRY[m].family] for m in models]))


def chart_distribution(T: pd.DataFrame, col: str, clip: float = 0.99):
    """One box plot per model of the scaled shift; titles past the clip quantile sit at the right edge."""
    import altair as alt

    models = list(T["model"].cat.categories)
    hi = float(T[col].quantile(clip))
    data = T.assign(model=T["model"].astype(str), value=T[col].clip(upper=hi))
    return (alt.Chart(data).mark_boxplot(extent=1.5, size=22, opacity=0.85)
            .encode(y=alt.Y("model:N", sort=models, title=None),
                    x=alt.X("value:Q", scale=alt.Scale(domain=[0, hi]),
                            title=f"{col} shift (share of the distance between two random products; "
                                  f"axis cut at the {clip:.0%} point)"),
                    color=model_color(alt, models))
            .properties(width=560, height=34 * len(models)))


def chart_groups(T: pd.DataFrame, col: str, group: str, order: list, colors: list, title: str,
                 n_boot: int = 2000, seed: int = 0, x_title: str | None = None):
    """Mean shift per model for each value of `group`, with 95% bootstrap intervals."""
    import altair as alt

    rows = []
    for (m, v), g in T.groupby(["model", group], observed=True):
        x = g[col].to_numpy()
        lo, hi = _boot(x, np.mean, n_boot, seed)
        rows.append({"model": str(m), group: v, "mean": x.mean(), "lo": lo, "hi": hi, "titles": len(x)})
    data = pd.DataFrame(rows)
    models = list(T["model"].cat.categories)
    base = alt.Chart(data).encode(y=alt.Y("model:N", sort=models, title=None),
                                  yOffset=alt.YOffset(f"{group}:N", sort=order))
    color = alt.Color(f"{group}:N", sort=order, scale=alt.Scale(domain=order, range=colors), title=title)
    bars = base.mark_rule(strokeWidth=2).encode(x=alt.X("lo:Q", title=x_title or f"mean {col} shift (95% interval)"),
                                                x2="hi:Q", color=color)
    dots = base.mark_point(filled=True, size=70).encode(
        x="mean:Q", color=color, tooltip=["model", group, "titles", alt.Tooltip("mean:Q", format=".4f")])
    return (bars + dots).properties(width=520, height=46 * len(models))
