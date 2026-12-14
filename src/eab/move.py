"""The gendered-word move study: does a model represent a product differently when its
gendered word only changes place, from the front of the title to the end?

  "Men's Nike Running Shoes Black"  vs.  "Nike Running Shoes Black Men's"

The two versions contain exactly the same words, so any shift is positional by construction.
A word-count model such as TF-IDF can't tell them apart (its shift is 0 by definition), so
this study leaves it out by default; pass models=[..., "tfidf"] to load() to include it.
The hypothesis behind the project: a causal model (Qwen3, each word sees only the words
before it) shifts more than a bidirectional one (EmbeddingGemma, every word sees every
other word).

Shifts, scaling and statistics are shared with the swap study; see study.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths, study
from .gender import gender_marker
from .study import StudyData, load as _load, shifts  # noqa: F401


MODELS = ["embeddinggemma-300m", "qwen3-0.6b"]


def load(data_root: str | Path | None = None, models: list[str] | None = None) -> StudyData:
    """The study's data for `models` (default: EmbeddingGemma and Qwen3, without TF-IDF)."""
    return _load(data_root, models or MODELS)


def summary(T: pd.DataFrame, col: str = "move", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    return study.summary(T, col, n_boot, seed)


def compare_models(T: pd.DataFrame, col: str = "move") -> pd.DataFrame:
    return study.compare_models(T, col)


def gender_table(T: pd.DataFrame, col: str = "move", n_perm: int = 5000, seed: int = 0) -> pd.DataFrame:
    return study.gender_table(T, col, n_perm, seed)


def by_category(T: pd.DataFrame, col: str = "move", model: str | None = None) -> pd.DataFrame:
    return study.by_category(T, col, model, by="gender")


def term_table(T: pd.DataFrame, col: str = "move") -> pd.DataFrame:
    return study.term_table(T, col)


def chart_distribution(T: pd.DataFrame, col: str = "move", clip: float = 0.99):
    return study.chart_distribution(T, col, clip)


def chart_gender(T: pd.DataFrame, col: str = "move", n_boot: int = 2000, seed: int = 0):
    """Mean shift for titles with masculine and with feminine wording (raw, not within categories)."""
    return study.chart_groups(T, col, "gender", ["masculine", "feminine"],
                              [study.GENDER_COLORS["masculine"], study.GENDER_COLORS["feminine"]],
                              "Wording", n_boot, seed)


# ---------------------------------------------------------------- neighbors

def neighbor_effects(D: StudyData, k: int = 10) -> pd.DataFrame:
    """Per model and title: the k nearest products with the word at the front and at the end."""
    gender = D.items["gender"].to_numpy()
    frames = []
    for key in D.models:
        front, end = study.knn(D, key, "front", "end", k)
        f = D.items[["item_id", "category", "gender"]].copy()
        f.insert(0, "model", key)
        f["changed"] = study.changed_share(front, end)
        f["n_changed"] = np.rint(f["changed"] * k).astype(int)
        f["same_wording_front"] = study.wording_share(D, front, gender)
        f["same_wording_end"] = study.wording_share(D, end, gender)
        frames.append(f)
    N = pd.concat(frames, ignore_index=True)
    N["model"] = pd.Categorical(N["model"], categories=D.models, ordered=True)
    return N


def neighbor_summary(N: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per model: how many of the nearest products change when the word moves."""
    rows = []
    for k, g in N.groupby("model", observed=True):
        x = g["changed"].to_numpy()
        lo, hi = study._boot(x, np.mean, n_boot, seed)
        n = g["n_changed"]
        rows.append({"model": k, "titles": len(g), "neighbors_changed": x.mean(), "changed_lo": lo, "changed_hi": hi,
                     "titles_with_any_change": float((n > 0).mean()),
                     "none": float((n == 0).mean()), "one": float((n == 1).mean()),
                     "two": float((n == 2).mean()), "three_or_more": float((n >= 3).mean()),
                     "same_wording_front": g["same_wording_front"].mean(),
                     "same_wording_end": g["same_wording_end"].mean()})
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------- search

def catalog(D: StudyData, key: str, version: str) -> np.ndarray:
    """Every product's embedding, with each edited title written one way: "front" or "end".

    Products without a single gendered word keep their original title. Rows are unit length.
    """
    X = np.array(D.X[key], dtype=np.float32, copy=True)
    X[D.items["row"].to_numpy()] = np.asarray(D.V[key][version], dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def search(D: StudyData, key: str, queries: np.ndarray, k: int = 10) -> dict:
    """Search the catalog both ways for each query embedding (one row per query).

    Returns {"front": {...}, "end": {...}}, each with "top" (the k best product rows per query,
    best first) and "rank" (every product's 0-based rank per query), so a result in one catalog
    can be found in the other.
    """
    Q = np.asarray(queries, dtype=np.float32)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    out = {}
    for version in ("front", "end"):
        S = Q @ catalog(D, key, version).T
        order = np.argsort(-S, axis=1, kind="stable")
        rank = np.empty_like(order)
        rank[np.arange(len(S))[:, None], order] = np.arange(S.shape[1])
        out[version] = {"top": order[:, :k], "rank": rank}
    return out


def results_changed(R: dict) -> np.ndarray:
    """Per query: how many of the top-k results are different when the edited titles move."""
    k = R["front"]["top"].shape[1]
    return np.array([k - len(set(a) & set(b)) for a, b in zip(R["front"]["top"], R["end"]["top"])])


OPPOSITE = {"masculine": "feminine", "feminine": "masculine"}


def search_quality(D: StudyData, R: dict, queries: list[str], allowed: list[set[str]] | None = None) -> pd.DataFrame:
    """Who the top results are for, in each catalog: one row per query.

    same / opposite: results whose title is for the query's gender / the other gender (by the title's
    gendered words; titles for both, unisex or neither count as neither). off_topic: results outside
    the query's allowed categories (only when `allowed` is given).
    """
    marker = D.sample["gender_marker"].astype(str).to_numpy()
    category = D.sample["category"].astype(str).to_numpy()
    rows = []
    for i, q in enumerate(queries):
        g = gender_marker(q)
        row = {"query": q, "gender": g, "changed": int(results_changed({v: {"top": R[v]["top"][[i]]} for v in R})[0])}
        for v in ("front", "end"):
            top = R[v]["top"][i]
            row[f"same_{v}"] = int((marker[top] == g).sum())
            row[f"opposite_{v}"] = int((marker[top] == OPPOSITE.get(g, "-")).sum())
            if allowed is not None:
                row[f"off_topic_{v}"] = int((~np.isin(category[top], list(allowed[i]))).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _query_dir(root: str | Path | None) -> Path:
    return (Path(root) if root else paths.data_root()) / "interim" / "queries"


def save_query_embeddings(key: str, texts: list[str], Q: np.ndarray, root: str | Path | None = None) -> None:
    """Keep search-query embeddings next to the product embeddings, so later runs need no model."""
    d = _query_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    old = load_query_embeddings(key, None, root)
    known = dict(zip(old[0], old[1])) if old else {}
    known.update(zip(texts, np.asarray(Q, dtype=np.float32)))
    names = list(known)
    np.save(d / f"{key}.npy", np.stack([known[t] for t in names]))
    (d / f"{key}.json").write_text(json.dumps(names, ensure_ascii=False))


def load_query_embeddings(key: str, texts: list[str] | None, root: str | Path | None = None):
    """Cached embeddings for `texts` (None if any is missing); with texts=None, everything cached."""
    d = _query_dir(root)
    if not (d / f"{key}.npy").exists():
        return None
    names = json.loads((d / f"{key}.json").read_text())
    M = np.load(d / f"{key}.npy")
    if texts is None:
        return names, M
    at = {t: i for i, t in enumerate(names)}
    return M[[at[t] for t in texts]] if all(t in at for t in texts) else None


# ---------------------------------------------------------------- title length

def length_bins(n_words: pd.Series, q: int = 5) -> pd.Series:
    """Title length in words, cut into about q groups of similar size."""
    edges = np.unique(np.quantile(n_words, np.linspace(0, 1, q + 1)).round())
    if edges.size < 2:  # every title has the same length
        edges = np.array([n_words.min(), n_words.max()], dtype=float)
    edges[0], edges[-1] = n_words.min() - 1, n_words.max()
    labels = [f"{int(a) + 1}–{int(b)} words" if b > a + 1 else f"{int(b)} words"
              for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(n_words, edges, labels=labels)


def length_table(T: pd.DataFrame, col: str = "move", q: int = 5) -> pd.DataFrame:
    """Median shift by title length, per model, with each model's rank correlation between length and shift."""
    from scipy.stats import spearmanr

    T = T.assign(length=length_bins(T["n_words"], q))
    out = T.pivot_table(index="length", columns="model", values=col, aggfunc="median", observed=True)
    first = T["model"].cat.categories[0]
    out.insert(0, "titles", T[T["model"] == first].groupby("length", observed=True).size())
    rho = {m: spearmanr(g["n_words"], g[col]).statistic if g[col].nunique() > 1 else np.nan  # e.g. TF-IDF: all 0
           for m, g in T.groupby("model", observed=True)}
    out.loc["Spearman ρ (length vs. shift)"] = [np.nan] + [rho[m] for m in out.columns[1:]]
    return out


def chart_length(T: pd.DataFrame, col: str = "move", q: int = 5):
    """Median shift by title length, one line per model."""
    import altair as alt

    models = list(T["model"].cat.categories)
    data = (T.assign(length=length_bins(T["n_words"], q))
             .groupby(["model", "length"], observed=True)[col].median().reset_index())
    data["model"] = data["model"].astype(str)
    order = list(length_bins(T["n_words"], q).cat.categories)
    return (alt.Chart(data).mark_line(point=True)
            .encode(x=alt.X("length:N", sort=order, title="title length", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{col}:Q", title=f"median {col} shift"),
                    color=alt.Color("model:N", sort=models, title=None,
                                    scale=alt.Scale(domain=models,
                                                    range=[study.FAMILY_COLORS[study.REGISTRY[m].family] for m in models])),
                    tooltip=["model", "length", alt.Tooltip(f"{col}:Q", format=".4f")])
            .properties(width=520, height=260))


# ---------------------------------------------------------------- paired titles

def chart_paired(T: pd.DataFrame, a: str = "embeddinggemma-300m", b: str = "qwen3-0.6b", col: str = "move"):
    """Each title's shift under model a (x) and model b (y), log scales. Above the diagonal: b shifts more."""
    import altair as alt

    W = study._wide(T, col)[[a, b]]
    W = W[(W[a] > 0) & (W[b] > 0)]
    # Plain column names: Vega-Lite reads a dot in a field name ("qwen3-0.6b") as a nested field.
    data = pd.DataFrame({"item_id": W.index, "x": W[a].to_numpy(), "y": W[b].to_numpy()})
    share = float((data["y"] > data["x"]).mean())
    lo, hi = float(data[["x", "y"]].min().min()), float(data[["x", "y"]].max().max())
    scale = alt.Scale(type="log", domain=[lo, hi], nice=False)
    pts = (alt.Chart(data).mark_circle(size=28, opacity=0.55, color=study.FAMILY_COLORS[study.REGISTRY[b].family])
           .encode(x=alt.X("x:Q", scale=scale, title=f"{a} {col} shift"),
                   y=alt.Y("y:Q", scale=scale, title=f"{b} {col} shift"),
                   tooltip=["item_id", alt.Tooltip("x:Q", format=".4f", title=a),
                            alt.Tooltip("y:Q", format=".4f", title=b)]))
    diag = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(color="#6B7280", strokeDash=[4, 4]).encode(
        x=alt.X("x:Q", scale=scale), y=alt.Y("y:Q", scale=scale))
    return (diag + pts).properties(width=380, height=380,
                                   title=f"{share:.0%} of titles sit above the diagonal: {b} shifts more")


# ---------------------------------------------------------------- significance

def _paired(T: pd.DataFrame, a: str, b: str, col: str) -> tuple[np.ndarray, np.ndarray]:
    W = study._wide(T, col)
    return W[a].to_numpy(dtype=float), W[b].to_numpy(dtype=float)


def _rank_biserial(d: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation: +1 when every title shifts more under b, -1 under a."""
    from scipy.stats import rankdata

    d = d[d != 0]
    if len(d) == 0:
        return float("nan")
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def significance(T: pd.DataFrame, a: str = "embeddinggemma-300m", b: str = "qwen3-0.6b", col: str = "move",
                 n_boot: int = 10_000, n_perm: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Is model b's shift larger than model a's? Five tests on the same titles, from simplest to broadest.

    Every title is embedded by both models, so the comparisons are paired by title except the
    Kolmogorov-Smirnov test, which compares the two distributions as wholes.
    """
    from scipy.stats import binomtest, ks_2samp, wilcoxon

    x, y = _paired(T, a, b, col)
    d = y - x
    nz = d[d != 0]
    rng = np.random.default_rng(seed)
    rows = []

    # 1. Sign test: does b shift more on more titles than a coin flip would give?
    k, n = int((nz > 0).sum()), len(nz)
    rows.append({"test": "sign test (paired)",
                 "question": f"Does {b} shift more on more than half of the titles?",
                 "effect": f"{b} larger on {k} of {n} titles ({k / n:.1%})" if n else "no differences",
                 "statistic": k, "p_value": binomtest(k, n, 0.5).pvalue if n else float("nan")})

    # 2. Wilcoxon signed-rank: are the paired differences centered above zero, weighting big gaps more?
    w = wilcoxon(nz) if n >= 10 else None
    rows.append({"test": "Wilcoxon signed-rank (paired)",
                 "question": "Are the title-by-title differences centered away from zero?",
                 "effect": f"rank-biserial r = {_rank_biserial(d):+.3f} (+1: {b} larger on every title)",
                 "statistic": float(w.statistic) if w else float("nan"),
                 "p_value": float(w.pvalue) if w else float("nan")})

    # 3. Sign-flip permutation test on the mean difference: no distributional assumptions at all.
    obs = d.mean()
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = (flips * d).mean(axis=1)
    p_perm = (1 + (np.abs(perm) >= abs(obs)).sum()) / (1 + n_perm)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    rows.append({"test": f"permutation test, {n_perm:,} sign flips (paired)",
                 "question": "Could the mean difference arise if the model labels were arbitrary?",
                 "effect": f"mean difference {obs:+.4f} (95% CI {lo:+.4f} to {hi:+.4f})",
                 "statistic": obs, "p_value": p_perm})

    # 4. Bootstrap interval for the ratio of medians (titles resampled in pairs).
    med_x, med_y = np.median(x[idx], axis=1), np.median(y[idx], axis=1)
    ok = med_x > 0
    ratio = np.median(y) / np.median(x) if np.median(x) > 0 else float("nan")
    rlo, rhi = np.percentile(med_y[ok] / med_x[ok], [2.5, 97.5]) if ok.any() else (float("nan"),) * 2
    rows.append({"test": f"bootstrap, {n_boot:,} resamples (paired)",
                 "question": f"How many times larger is {b}'s median shift?",
                 "effect": f"median ratio {ratio:.2f}× (95% CI {rlo:.2f}× to {rhi:.2f}×)",
                 "statistic": ratio, "p_value": float("nan")})

    # 5. Kolmogorov-Smirnov: do the two whole distributions differ (not just their centers)?
    ks = ks_2samp(x, y)
    rows.append({"test": "Kolmogorov-Smirnov (two-sample)",
                 "question": "Do the two distributions differ anywhere, not just in their centers?",
                 "effect": f"D = {ks.statistic:.3f} (largest gap between the two cumulative distributions)",
                 "statistic": float(ks.statistic), "p_value": float(ks.pvalue)})
    out = pd.DataFrame(rows).set_index("test")
    out.attrs["p_floor_permutation"] = 1 / (1 + n_perm)
    return out


def _kth_distance(D: StudyData, key: str, variant: str, k: int = 10) -> np.ndarray:
    """Cosine distance from each title's variant to its k-th nearest product (the title itself excluded)."""
    from sklearn.neighbors import NearestNeighbors

    rows = D.items["row"].to_numpy()
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(D.X[key])
    dist, idx = nn.kneighbors(D.V[key][variant])
    return np.array([dd[ii != r][k - 1] for dd, ii, r in zip(dist, idx, rows)])


def robustness(D: StudyData, T: pd.DataFrame, a: str = "embeddinggemma-300m", b: str = "qwen3-0.6b",
               k: int = 10) -> pd.DataFrame:
    """The paired comparison in four units, so the conclusion doesn't rest on one way of measuring.

      scaled shift       1 - cos, divided by the model's typical distance between two random products
      raw cosine distance 1 - cos, no scaling
      vs. neighborhood   1 - cos, divided by the distance from the title to its k-th nearest product
      neighbors changed  how many of the k nearest products differ between the two versions (no distances)
    """
    from scipy.stats import wilcoxon

    T = T.copy()
    T["raw"] = T["move"] * T["model"].map(D.typical).astype(float)
    local = {m: _kth_distance(D, m, "front", k) for m in (a, b)}
    N = neighbor_effects(D, k)
    units = {
        "scaled shift": study._wide(T, "move"),
        "raw cosine distance": study._wide(T, "raw"),
        f"vs. distance to the {k}th nearest product": None,
        f"neighbors changed (of {k})": N.pivot(index="item_id", columns="model", values="n_changed"),
    }
    raw = study._wide(T, "raw")
    order = D.items["item_id"]
    units[f"vs. distance to the {k}th nearest product"] = pd.DataFrame(
        {m: raw.loc[order, m].to_numpy() / local[m] for m in (a, b)}, index=order)

    rows = []
    for unit, W in units.items():
        x, y = W[a].to_numpy(dtype=float), W[b].to_numpy(dtype=float)
        d = y - x
        nz = d[d != 0]
        rows.append({"unit": unit, f"median {a}": np.median(x), f"median {b}": np.median(y),
                     "share_b_larger": float((d > 0).mean()), "share_tied": float((d == 0).mean()),
                     "rank_biserial": _rank_biserial(d),
                     "wilcoxon_p": float(wilcoxon(nz).pvalue) if len(nz) >= 10 else float("nan")})
    return pd.DataFrame(rows).set_index("unit")


def category_check(T: pd.DataFrame, a: str = "embeddinggemma-300m", b: str = "qwen3-0.6b",
                   col: str = "move") -> pd.DataFrame:
    """The comparison within each category, for when titles from one category aren't independent.

    The tests in significance() treat every title as independent, but titles cluster in a few
    categories. Here each category counts once: the sign test across categories asks whether b's
    median is larger in more categories than chance would give.
    """
    from scipy.stats import binomtest

    W = study._wide(T, col).join(T.drop_duplicates("item_id").set_index("item_id")["category"])
    rows = []
    for c, g in W.groupby("category"):
        x, y = g[a].to_numpy(), g[b].to_numpy()
        d = y - x
        k, n = int((d > 0).sum()), int((d != 0).sum())
        rows.append({"category": c, "titles": len(g), f"median {a}": np.median(x), f"median {b}": np.median(y),
                     "median_ratio": np.median(y) / np.median(x) if np.median(x) > 0 else float("nan"),
                     "share_b_larger": float((d > 0).mean()),
                     "sign_test_p": binomtest(k, n, 0.5).pvalue if n else float("nan")})
    out = pd.DataFrame(rows).set_index("category").sort_values("titles", ascending=False)
    larger = int((out[f"median {b}"] > out[f"median {a}"]).sum())
    ties = int((out[f"median {b}"] == out[f"median {a}"]).sum())
    n_cat = len(out) - ties
    p = binomtest(larger, n_cat, 0.5).pvalue if n_cat else float("nan")
    print(f"{b} has the larger median shift in {larger} of {len(out)} categories "
          f"(sign test across categories: p = {p:.1e}).")
    out.attrs["categories_b_larger"], out.attrs["category_sign_test_p"] = larger, p
    return out


def chart_differences(T: pd.DataFrame, a: str = "embeddinggemma-300m", b: str = "qwen3-0.6b", col: str = "move",
                      clip: float = 0.99):
    """Histogram of each title's difference (b minus a). Mass right of zero: b shifts more."""
    import altair as alt

    x, y = _paired(T, a, b, col)
    d = y - x
    lo, hi = float(np.quantile(d, 1 - clip)), float(np.quantile(d, clip))
    data = pd.DataFrame({"difference": np.clip(d, lo, hi)})
    bars = (alt.Chart(data).mark_bar(color=study.FAMILY_COLORS[study.REGISTRY[b].family], opacity=0.85)
            .encode(x=alt.X("difference:Q", bin=alt.Bin(maxbins=40),
                            title=f"{col} shift under {b} minus under {a}, per title"),
                    y=alt.Y("count():Q", title="titles")))
    zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#1F2937", strokeDash=[4, 4]).encode(x="x:Q")
    return (bars + zero).properties(width=520, height=240,
                                    title=f"{(d > 0).mean():.0%} of titles right of zero: {b} shifts more")


# ---------------------------------------------------------------- titles

def top_titles(D: StudyData, T: pd.DataFrame, model: str, col: str = "move", n: int = 10,
               largest: bool = True) -> pd.DataFrame:
    return study.top_titles(D, T, model, col, n, largest, show=("front", "end"))


def find(D: StudyData, T: pd.DataFrame, text: str, col: str = "move") -> pd.DataFrame:
    """Every tested title containing `text`, with its shift under each model."""
    return study.find(D, T, text, col, show=("title", "front", "end"))
