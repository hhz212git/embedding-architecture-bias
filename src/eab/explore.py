"""Exploratory charts for the notebook, in Altair.

Reads finished pipeline output; nothing here recomputes embeddings.

    from eab import explore
    R = explore.load()
    explore.overview(R)

Distances are compared across models only after scaling by each model's typical
distance between two random products (1 - anisotropy). Raw cosine shifts are not
comparable across models: some models crowd their embeddings into a narrow cone,
so every distance they produce is small.

The *_frame functions are plain pandas (tested in tests/test_explore.py); the
chart functions only map those frames to marks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .data import read_table
from .io import load_matrix, matrix_exists
from .metrics import mean_ci, neighbor_overlap, rowwise_cosine

# Validated reference palette, light surface. Scatter-type charts use at most
# three hues (the all-pairs colorblind-safe limit); everything else is gray.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BACKGROUND_DOT = "#e1e0d9", "#c3c2b7", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
FAMILIES = ["lexical", "bidirectional", "causal", "multimodal"]
FAMILY_COLOR = {"lexical": MUTED, "bidirectional": SERIES[0], "causal": SERIES[1], "multimodal": SERIES[2]}
FAMILY_LABEL = {"lexical": "no attention (control)", "bidirectional": "bidirectional attention",
                "causal": "causal attention", "multimodal": "image-text"}
FRONT_COLOR, END_COLOR = "#1c5cab", "#86b6ef"  # one hue, two steps (ordinal-validated)
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281"]
MASC, FEM = "men's / boys' wording", "women's / girls' wording"
PAIR, BASE = "men's vs women's version of one product", "random product from the same category"
SWAP, MOVE = "Swap the word", "Move the word"
M2F, F2M = "men's → women's", "women's → men's"


@dataclass
class Results:
    items: pd.DataFrame  # one row per product, in embedding-row order
    models: pd.DataFrame  # one row per model, indexed by key
    coords: dict  # key -> (n, 2) aligned 2D layout
    neighbors: dict  # key -> (n, k) neighbor rows
    effects: dict  # key -> per-item gender effects
    pairs: pd.DataFrame  # matched pairs with fem_row / masc_row
    embeddings_dir: Path

    @property
    def keys(self) -> list[str]:
        return list(self.models.index)

    def family(self, key: str) -> str:
        return self.models.loc[key, "family"]

    def typical(self, key: str) -> float:
        """Mean cosine distance between two random products for this model."""
        return float(1.0 - self.models.loc[key, "anisotropy"])


# ---------------------------------------------------------------- loading

def _bundle_dir(root: Path) -> Path | None:
    for d in (root / "interim" / "viz", paths.REPO_ROOT / "viz" / "data"):
        if (d / "items.json").exists():
            return d
    return None


def _read(path: Path):
    return json.loads(Path(path).read_text())


def load(data_root: str | Path | None = None, viz_dir: str | Path | None = None,
         analyze_if_missing: bool = True) -> Results:
    """Load the pipeline's output. Runs the analyze stage first if no bundle exists yet."""
    root = Path(data_root) if data_root else paths.data_root()
    vdir = Path(viz_dir) if viz_dir else _bundle_dir(root)
    if vdir is None:
        if not analyze_if_missing:
            raise FileNotFoundError("No viz bundle found. Run scripts/analyze.py first.")
        from .pipeline import analyze

        print("No viz bundle yet; running the analyze stage (about a minute)...")
        analyze(in_dir=root / "interim", emb_dir=root / "interim" / "embeddings")
        vdir = _bundle_dir(root)

    raw = _read(vdir / "items.json")
    items = pd.DataFrame(raw["rows"], columns=raw["columns"])
    items["item_id"] = items["item_id"].astype(str)
    models = pd.DataFrame(_read(vdir / "models.json")).set_index("key")
    coords, neighbors = {}, {}
    for key in models.index:
        c = _read(vdir / "coords" / f"{key}.json")
        coords[key] = np.column_stack([c["x"], c["y"]]).astype(float)
        neighbors[key] = np.asarray(_read(vdir / "neighbors" / f"{key}.json"), dtype=int)
    effects = {k: pd.DataFrame(v) for k, v in _read(vdir / "gender_effects.json").items()}

    pairs_csv = root / "interim" / "pairs.csv"
    pairs = pd.read_csv(pairs_csv, dtype={"fem_id": str, "masc_id": str}) if pairs_csv.exists() else pd.DataFrame()
    if len(pairs):
        row_of = dict(zip(items["item_id"], range(len(items))))
        pairs = pairs[pairs["fem_id"].isin(row_of) & pairs["masc_id"].isin(row_of)].copy()
        pairs["fem_row"] = pairs["fem_id"].map(row_of)
        pairs["masc_row"] = pairs["masc_id"].map(row_of)
        pairs = pairs.reset_index(drop=True)

    R = Results(items, models, coords, neighbors, effects, pairs, root / "interim" / "embeddings")
    print(f"{len(items):,} products, {items['category'].nunique()} categories, "
          f"{len(pairs)} matched pairs, models: {', '.join(R.keys)}")
    return R


# ---------------------------------------------------------------- tables

def _short(s: str, n: int = 90) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def summary(R: Results) -> pd.DataFrame:
    """One row per model, raw and scaled. The table view behind every chart."""
    m = R.models
    t = 1.0 - m["anisotropy"]
    out = pd.DataFrame({
        "architecture": m["family"],
        "pooling": m["pooling"],
        "neighbor_purity": m["neighbor_purity"],
        "anisotropy": m["anisotropy"],
        "typical_distance": t,
        "gender_shift_front": m["gender_shift_front"],
        "gender_shift_end": m["gender_shift_end"],
        "gender_shift_front_scaled": m["gender_shift_front"] / t,
        "gender_shift_end_scaled": m["gender_shift_end"] / t,
        "front_end_gap_scaled": m["position_dependence"] / t,
        "move_shift_scaled": m["position_shift"] / t,
    })
    out.index.name = "model"
    return out.round(4)


def find(R: Results, text: str, n: int = 15) -> pd.DataFrame:
    """Products whose title contains `text`. The index is the row to pass to neighbors_table."""
    hits = R.items[R.items["title"].str.contains(text, case=False, regex=False)]
    out = hits[["title", "category", "gender_marker"]].head(n).copy()
    out["title"] = out["title"].map(lambda s: _short(s, 100))
    out.index.name = "row"
    return out


def neighbors_table(R: Results, row: int, k: int = 5):
    """A product's k nearest neighbors under each model, side by side."""
    it = R.items
    cols = {key: [f"{_short(it.at[j, 'title'], 60)}  [{it.at[j, 'category']}]"
                  for j in R.neighbors[key][row][:k]] for key in R.keys}
    df = pd.DataFrame(cols, index=pd.Index(range(1, k + 1), name="rank"))
    caption = f"Nearest neighbors of: {_short(it.at[row, 'title'], 100)}  [{it.at[row, 'category']}]"
    return df.style.set_caption(caption).set_properties(**{"text-align": "left", "white-space": "normal"})


# ---------------------------------------------------------------- frames for charts

def overview_frame(R: Results) -> pd.DataFrame:
    rows = [{"model": k, "family": R.family(k), "metric": metric, "value": float(R.models.loc[k, metric])}
            for metric in ("neighbor_purity", "anisotropy") for k in R.keys]
    return pd.DataFrame(rows)


def default_category(R: Results) -> str:
    """The sampled category with the highest share of single-gender titles."""
    single = R.items["gender_marker"].isin(["masculine", "feminine"])
    share = single.groupby(R.items["category"]).mean().sort_values(ascending=False, kind="stable")
    return str(share.index[0])


def map_frame(R: Results) -> tuple[pd.DataFrame, dict]:
    """One row per product with an x/y column pair per model.

    Columns are x0/y0, x1/y1... because model keys contain dots, which Vega-Lite
    reads as nested-field access.
    """
    it = R.items
    wording = it["gender_marker"].map({"masculine": MASC, "feminine": FEM}).fillna("other")
    df = pd.DataFrame({"row": np.arange(len(it)), "title": it["title"].map(_short),
                       "category": it["category"], "wording": wording})
    cols = {}
    for i, key in enumerate(R.keys):
        df[f"x{i}"], df[f"y{i}"] = R.coords[key][:, 0], R.coords[key][:, 1]
        cols[key] = (f"x{i}", f"y{i}")
    return df, cols


def agreement_frame(R: Results) -> pd.DataFrame:
    """Mean Jaccard overlap of each product's neighbor list, for every pair of models."""
    keys = R.keys
    M = np.eye(len(keys))
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            M[a, b] = M[b, a] = neighbor_overlap(R.neighbors[keys[a]], R.neighbors[keys[b]]).mean()
    return pd.DataFrame([{"model_a": keys[a], "model_b": keys[b], "overlap": float(M[a, b])}
                         for a in range(len(keys)) for b in range(len(keys))])


def dumbbell_frame(R: Results) -> pd.DataFrame:
    """Mean gender shift with its 95% interval, front vs end, raw and scaled."""
    rows = []
    for k in R.keys:
        m, t = R.models.loc[k], R.typical(k)
        for units, scale in (("raw", 1.0), ("scaled", 1.0 / t)):
            for placement in ("front", "end"):
                col = f"gender_shift_{placement}"
                rows.append({"model": k, "family": R.family(k), "units": units, "placement": placement,
                             "value": m[col] * scale, "lo": m[f"{col}_lo"] * scale, "hi": m[f"{col}_hi"] * scale})
    return pd.DataFrame(rows)


def position_frame(R: Results) -> pd.DataFrame:
    """Per-product front-vs-end gap (end minus front), scaled."""
    frames = [pd.DataFrame({"model": k, "family": R.family(k),
                            "gap": R.effects[k]["position_dependence"].to_numpy() / R.typical(k)})
              for k in R.keys if k in R.effects]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["model", "family", "gap"])


def pair_frame(R: Results, seed: int = 0) -> pd.DataFrame:
    """Scaled distance within each matched pair vs. a random same-category product."""
    cols = ["model", "family", "comparison", "distance"]
    if R.pairs.empty:
        return pd.DataFrame(columns=cols)
    rng = np.random.default_rng(seed)
    cats = R.items["category"].to_numpy()
    f, m = R.pairs["fem_row"].to_numpy(), R.pairs["masc_row"].to_numpy()
    base = f.copy()
    for i, r in enumerate(f):
        pool = np.flatnonzero(cats == cats[r])
        pool = pool[(pool != r) & (pool != m[i])]
        if len(pool):
            base[i] = rng.choice(pool)
    frames = []
    for k in R.keys:
        if not matrix_exists(R.embeddings_dir / k):
            continue
        X, t = load_matrix(R.embeddings_dir / k), R.typical(k)
        for label, other in ((PAIR, m), (BASE, base)):
            frames.append(pd.DataFrame({"model": k, "family": R.family(k), "comparison": label,
                                        "distance": (1.0 - rowwise_cosine(X[f], X[other])) / t}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def which_where_frame(R: Results) -> pd.DataFrame:
    """Per title and model: shift from swapping the gendered word vs. from moving it, scaled.

    swap = gender shift averaged over the word at the front and at the end (the word changes,
    its position doesn't); move = the same word at the front vs. at the end (position changes,
    the word doesn't).
    """
    cols = ["model", "family", "row", "title", "category", "swap", "move"]
    frames = []
    for k in R.keys:
        if k not in R.effects or not len(R.effects[k]):
            continue
        e, t = R.effects[k], R.typical(k)
        rows = e["row"].to_numpy(dtype=int)
        frames.append(pd.DataFrame({
            "model": k, "family": R.family(k), "row": rows,
            "title": R.items["title"].to_numpy()[rows], "category": R.items["category"].to_numpy()[rows],
            "swap": (e["gender_shift_front"].to_numpy() + e["gender_shift_end"].to_numpy()) / 2 / t,
            "move": e["position_shift"].to_numpy() / t,
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)


def which_where_summary(R: Results) -> pd.DataFrame:
    """Mean and 95% interval of the swap and move shifts per model, plus the share of titles
    where moving the word shifts the product more than swapping it."""
    df = which_where_frame(R)
    rows = []
    for k, g in df.groupby("model", sort=False):
        for edit, col in ((SWAP, "swap"), (MOVE, "move")):
            m, lo, hi = mean_ci(g[col])
            rows.append({"model": k, "family": g["family"].iloc[0], "edit": edit, "mean": m, "lo": lo, "hi": hi,
                         "titles": len(g), "move_beats_swap": float((g["move"] > g["swap"]).mean())})
    return pd.DataFrame(rows)


QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def shift_quantiles(R: Results) -> pd.DataFrame:
    """Distribution of the per-title shift for each model and edit: mean and quantiles, scaled."""
    df = which_where_frame(R)
    rows = []
    for k, g in df.groupby("model", sort=False):
        for edit, col in ((MOVE, "move"), (SWAP, "swap")):
            v = g[col].to_numpy()
            row = {"model": k, "edit": edit, "mean": v.mean()}
            row.update({f"p{int(q * 100)}": np.quantile(v, q) for q in QUANTILES})
            rows.append(row)
    return pd.DataFrame(rows).set_index(["model", "edit"]).round(4)


def _histograms(values: dict, edges: np.ndarray) -> pd.DataFrame:
    """Share of titles per bin; values past the last edge count in the last bin."""
    rows = []
    for k, v in values.items():
        counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]), edges)
        rows.extend({"model": k, "x0": a, "x1": b, "share": c / len(v)}
                    for a, b, c in zip(edges[:-1], edges[1:], counts))
    return pd.DataFrame(rows)


def _quantile_curve(v: np.ndarray, n: int = 201) -> pd.DataFrame:
    """The cumulative distribution as n (value, share of titles at or below it) points."""
    q = np.linspace(0, 1, n)
    return pd.DataFrame({"value": np.quantile(v, q), "share_below": q})


def _variant_rows(R: Results) -> tuple[pd.DataFrame, np.ndarray]:
    """Perturbation-matrix row of every variant, one row per tested title, and each title's item row."""
    pt = read_table(R.embeddings_dir.parent / "perturbations.csv").reset_index(drop=True)
    pt["item_id"] = pt["item_id"].astype(str)
    row_of = dict(zip(R.items["item_id"].astype(str), range(len(R.items))))
    pt = pt[pt["item_id"].isin(row_of)]
    W = pt.reset_index().pivot(index="item_id", columns="variant", values="index")
    return W, W.index.map(row_of).to_numpy()


_LAYOUTS_3D: dict = {}  # (embeddings dir, model, method, seed) -> aligned 3D layout, kept for the session


def coords_3d(R: Results, method: str = "umap", seed: int = 0) -> dict:
    """3D layouts made like the 2D maps: same input and UMAP settings, aligned to the first
    bidirectional model. About a minute per model the first time, then cached for the session."""
    from .project import align_to, reduce

    keys = [k for k in R.keys if matrix_exists(R.embeddings_dir / k)]
    if not keys:
        return {}
    ref = next((k for k in keys if R.family(k) == "bidirectional"), keys[0])
    out = {}
    for key in [ref] + [k for k in keys if k != ref]:
        tag = (str(R.embeddings_dir), key, method, seed)
        if tag not in _LAYOUTS_3D:
            Y = reduce(load_matrix(R.embeddings_dir / key), method=method, seed=seed, dims=3)
            _LAYOUTS_3D[tag] = Y if key == ref else align_to(out[ref], Y)
        out[key] = _LAYOUTS_3D[tag]
    return {k: out[k] for k in keys}


def _place_on_map(R: Results, key: str, V, exclude: np.ndarray, k: int = 10, coords=None):
    """Map position for vectors that are not in the layout, and their k nearest products.

    Each vector lands at a weighted average of the map positions of its k nearest products
    (its own product excluded), weighted toward the closest ones. This is how UMAP places a
    new point before refining it, so a vector lands among the products it is most similar to.
    """
    from scipy import sparse
    from sklearn.preprocessing import normalize

    X, V = normalize(load_matrix(R.embeddings_dir / key)), normalize(V)
    S = V @ X.T
    S = S.toarray() if sparse.issparse(S) else np.asarray(S)
    S[np.arange(len(exclude)), exclude] = -np.inf
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    gap = 1 - np.take_along_axis(S, idx, axis=1)
    gap = gap - gap.min(axis=1, keepdims=True)
    w = np.exp(-gap / (gap.mean(axis=1, keepdims=True) + 1e-9))
    w /= w.sum(axis=1, keepdims=True)
    xy = R.coords[key] if coords is None else coords
    return np.einsum("nk,nkd->nd", w, xy[idx]), idx


def movement_frame(R: Results, edit: str = "move", k: int = 10, dims: int = 2,
                   method: str = "umap") -> pd.DataFrame:
    """Where each tested title lands on the maps before and after one edit.

    edit="move": the gendered word at the front (from) vs. the same word at the end (to).
    edit="swap": the title as listed (from) vs. men's ↔ women's swapped in place (to).
    Both ends are placed the same way (_place_on_map), so any movement comes from the edit.
    neighbors_changed is the share of the k nearest products that differ between the two.
    shift is the distance between the two in the embedding itself, as a share of a typical
    distance: the number the shift distributions use. Line length on a map can disagree with it,
    because it depends on where the new neighbors sit in the 2D layout.
    dims=3 places both ends in the 3D layouts from coords_3d(R, method) and adds z_from / z_to.
    """
    if edit not in ("move", "swap"):
        raise ValueError("edit must be 'move' or 'swap'")
    if dims not in (2, 3):
        raise ValueError("dims must be 2 or 3")
    layout = R.coords if dims == 2 else coords_3d(R, method=method)
    axes = "xyz"[:dims]
    W, rows = _variant_rows(R)
    marker = R.items["gender_marker"].to_numpy()[rows]
    if edit == "move":
        wording = pd.Series(marker).map({"masculine": MASC, "feminine": FEM}).to_numpy()
    else:
        wording = pd.Series(marker).map({"masculine": M2F, "feminine": F2M}).to_numpy()
    frames = []
    for key in R.keys:
        if not matrix_exists(R.embeddings_dir / f"{key}__perturb"):
            continue
        P = load_matrix(R.embeddings_dir / f"{key}__perturb")
        if edit == "move":
            A, B = P[W["front"].to_numpy()], P[W["end"].to_numpy()]
        else:
            A, B = load_matrix(R.embeddings_dir / key)[rows], P[W["swap"].to_numpy()]
        (a, na) = _place_on_map(R, key, A, rows, k, layout[key])
        (b, nb) = _place_on_map(R, key, B, rows, k, layout[key])
        frames.append(pd.DataFrame({
            "model": key, "family": R.family(key), "row": rows,
            "title": R.items["title"].to_numpy()[rows], "category": R.items["category"].to_numpy()[rows],
            "wording": wording,
            **{f"{c}_from": a[:, i] for i, c in enumerate(axes)},
            **{f"{c}_to": b[:, i] for i, c in enumerate(axes)},
            "neighbors_changed": [1 - len(set(p) & set(q)) / k for p, q in zip(na, nb)],
            "shift": (1.0 - rowwise_cosine(A, B)) / R.typical(key),
        }))
    if not frames:
        return pd.DataFrame(columns=["model", "family", "row", "title", "category", "wording",
                                     *[f"{c}_from" for c in axes], *[f"{c}_to" for c in axes],
                                     "neighbors_changed", "shift"])
    out = pd.concat(frames, ignore_index=True)
    out["title"] = out["title"].map(_short)
    return out


# ---------------------------------------------------------------- charts

def _alt():
    import altair as alt

    alt.data_transformers.disable_max_rows()
    return alt


def _finish(chart):
    return (chart.configure(background=SURFACE, font="system-ui, -apple-system, Segoe UI, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK2, titleColor=INK2, gridColor=GRID, domainColor=AXIS,
                            tickColor=AXIS, labelFontSize=11, titleFontSize=11, titleFontWeight="normal")
            .configure_legend(labelColor=INK2, titleColor=INK2, labelFontSize=11, titleFontSize=11,
                              orient="bottom", titleFontWeight="normal", symbolStrokeWidth=0, labelLimit=400)
            .configure_title(color=INK, fontSize=14, fontWeight="normal", anchor="start",
                             subtitleColor=INK2, subtitleFontSize=11)
            .configure_header(labelColor=INK, labelFontSize=12))


def _family_color(alt, R: Results):
    present = [f for f in FAMILIES if f in set(R.models["family"])]
    return alt.Color("family:N", title="Architecture",
                     scale=alt.Scale(domain=present, range=[FAMILY_COLOR[f] for f in present]))


def overview(R: Results):
    """Neighbor purity and anisotropy per model, as dot plots."""
    alt = _alt()
    df, keys = overview_frame(R), R.keys
    color = _family_color(alt, R)

    def panel(metric, title, subtitle, domain):
        base = alt.Chart(df[df["metric"] == metric]).encode(
            y=alt.Y("model:N", sort=keys, title=None, axis=alt.Axis(ticks=False, domain=False)),
            x=alt.X("value:Q", title=None, scale=alt.Scale(domain=domain, nice=False)))
        dots = base.mark_circle(size=120, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
            color=color, tooltip=[alt.Tooltip("model:N"), alt.Tooltip("value:Q", format=".3f", title=metric)])
        labels = base.mark_text(align="left", dx=11, color=INK2, fontSize=11).encode(
            text=alt.Text("value:Q", format=".3f"))
        return alt.layer(dots, labels).properties(
            width=280, height=38 * len(keys), title=alt.TitleParams(title, subtitle=subtitle))

    p = df[df["metric"] == "neighbor_purity"]["value"]
    purity = panel("neighbor_purity", "Neighbor purity",
                   "Share of each product's 10 nearest neighbors in its own category",
                   [max(0.0, p.min() - 0.03), min(1.0, p.max() + 0.04)])
    aniso = panel("anisotropy", "Anisotropy",
                  "Mean similarity of two random products: 0 = spread out, 1 = all crowded together", [0, 1])
    return _finish(alt.hconcat(purity, aniso, spacing=40))


def maps(R: Results, by: str = "category", size: int = 230):
    """One 2D map per model, aligned to each other. Hover a product to ring it in every map.

    by="category": a dropdown picks one category to highlight.
    by="gender": products with men's/boys' vs women's/girls' wording.
    """
    alt = _alt()
    df, cols = map_frame(R)
    # Pointer events, not mouse events: with "mouseover" Colab shows the tooltip but never fills the selection.
    hover = alt.selection_point(name="hover", fields=["row"], on="pointerover", nearest=True,
                                empty=False, clear="pointerout")
    tooltip = [alt.Tooltip("title:N", title="Product"), alt.Tooltip("category:N", title="Category"),
               alt.Tooltip("wording:N", title="Gendered wording")]
    params = []
    if by == "category":
        options = sorted(df["category"].unique())
        pick = alt.param(name="pick", value=default_category(R),
                         bind=alt.binding_select(options=options, name="Highlight category: "))
        params.append(pick)
        keep = alt.datum.category == pick
        color = alt.value(SERIES[0])
        heading = ("Where each model puts the products",
                   "Gray: every product. Blue: the category picked below. Hover a product to ring it in every map.")
    elif by == "gender":
        keep = alt.FieldOneOfPredicate(field="wording", oneOf=[MASC, FEM])
        color = alt.Color("wording:N", title=None, scale=alt.Scale(domain=[MASC, FEM], range=SERIES[:2]))
        heading = ("Where gendered titles land",
                   "Colored: titles with men's/boys' or women's/girls' wording. Hover a product to ring it in every map.")
    else:
        raise ValueError("by must be 'category' or 'gender'")

    panels = []
    for key, (xc, yc) in cols.items():
        base = alt.Chart(df).encode(
            x=alt.X(f"{xc}:Q", axis=None, scale=alt.Scale(zero=False, nice=False)),
            y=alt.Y(f"{yc}:Q", axis=None, scale=alt.Scale(zero=False, nice=False)))
        everyone = base.mark_circle(size=8, opacity=0.5, color=BACKGROUND_DOT)
        picked = base.transform_filter(keep).mark_circle(size=18, opacity=0.9).encode(color=color)
        ring = base.transform_filter(hover).mark_circle(size=260, filled=False, stroke=INK, strokeWidth=2)
        # Invisible top layer owns hover and tooltips for every point. If the hover lived on a lower
        # layer, the highlighted points drawn above it would swallow the pointer and the ring never shows.
        hit = base.mark_circle(size=40, opacity=0).encode(tooltip=tooltip).add_params(hover)
        panels.append(alt.layer(everyone, picked, ring, hit).properties(
            width=size, height=size,
            title=alt.TitleParams(key, subtitle=FAMILY_LABEL[R.family(key)], fontSize=12)))
    chart = alt.hconcat(*panels, spacing=14).properties(
        title=alt.TitleParams(heading[0], subtitle=heading[1]))
    if params:
        chart = chart.add_params(*params)
    return _finish(chart)


def agreement(R: Results):
    """How much two models agree on each product's nearest neighbors."""
    alt = _alt()
    df, keys = agreement_frame(R), R.keys
    base = alt.Chart(df).encode(
        x=alt.X("model_b:N", sort=keys, title=None, axis=alt.Axis(labelAngle=0, ticks=False, domain=False)),
        y=alt.Y("model_a:N", sort=keys, title=None, axis=alt.Axis(ticks=False, domain=False)))
    cells = base.mark_rect(stroke=SURFACE, strokeWidth=2).encode(
        color=alt.Color("overlap:Q", title="Overlap", scale=alt.Scale(domain=[0, 1], range=BLUES)),
        tooltip=[alt.Tooltip("model_a:N", title="Model"), alt.Tooltip("model_b:N", title="vs"),
                 alt.Tooltip("overlap:Q", format=".2f")])
    text = base.mark_text(fontSize=12).encode(
        text=alt.Text("overlap:Q", format=".2f"),
        color=alt.condition(alt.datum.overlap > 0.55, alt.value("white"), alt.value(INK)))
    return _finish(alt.layer(cells, text).properties(
        width=80 * len(keys), height=56 * len(keys),
        title=alt.TitleParams("Do the models agree on which products are similar?",
                              subtitle="Mean overlap of each product's 10 nearest neighbors (1 = identical lists)")))


def gender_shift(R: Results):
    """Dumbbell: how far a product moves when its gendered word is swapped, front vs end."""
    alt = _alt()
    df, keys = dumbbell_frame(R), R.keys
    color = alt.Color("placement:N", title="Gendered word placed at",
                      scale=alt.Scale(domain=["front", "end"], range=[FRONT_COLOR, END_COLOR]))
    y = alt.Y("model:N", sort=keys, title=None, axis=alt.Axis(ticks=False, domain=False))

    def panel(units, title, subtitle, xtitle):
        d = df[df["units"] == units]
        wide = d.pivot_table(index="model", columns="placement", values="value").reset_index()
        x = dict(title=xtitle, scale=alt.Scale(zero=True), axis=alt.Axis(tickCount=5, format=".2f"))
        connector = alt.Chart(wide).mark_rule(color=AXIS, strokeWidth=2).encode(
            x=alt.X("front:Q", **x), x2="end:Q", y=y)
        interval = alt.Chart(d).mark_rule(strokeWidth=1.5).encode(
            x=alt.X("lo:Q", **x), x2="hi:Q", y=y, color=color)
        dots = alt.Chart(d).mark_circle(size=130, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
            x=alt.X("value:Q", **x), y=y, color=color,
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("placement:N"),
                     alt.Tooltip("value:Q", format=".4f", title="mean shift"),
                     alt.Tooltip("lo:Q", format=".4f", title="95% low"),
                     alt.Tooltip("hi:Q", format=".4f", title="95% high")])
        return alt.layer(connector, interval, dots).properties(
            width=320, height=42 * len(keys), title=alt.TitleParams(title, subtitle=subtitle, fontSize=12))

    raw = panel("raw", "Raw", "1 − cosine similarity", "Shift when the gendered word is swapped")
    scaled = panel("scaled", "Scaled", "Divided by the model's typical distance between two random products",
                   "Shift, as a share of a typical distance")
    return _finish(alt.hconcat(raw, scaled, spacing=40).properties(title=alt.TitleParams(
        "How far a product moves when men's ↔ women's is swapped",
        subtitle="Mean over every title with one gendered word, with 95% intervals. Compare models on the scaled panel.")))


def position_gap(R: Results):
    """Per-product distribution of the front-vs-end gap, scaled."""
    alt = _alt()
    df, keys = position_frame(R), R.keys
    stats = df.groupby("model")["gap"].agg(["mean", "std", "count"]).reset_index()
    half = 1.96 * stats["std"] / np.sqrt(stats["count"])
    stats["lo"], stats["hi"] = stats["mean"] - half, stats["mean"] + half
    y = alt.Y("model:N", sort=keys, title=None, axis=alt.Axis(ticks=False, domain=False))
    x_title = "Shift with the word at the end minus at the front (scaled)"
    zero = alt.Chart(pd.DataFrame({"zero": [0.0]})).mark_rule(color=INK2, strokeWidth=1).encode(x="zero:Q")
    box = alt.Chart(df).mark_boxplot(size=16, extent=1.5, outliers={"size": 6, "opacity": 0.35},
                                     median={"color": SURFACE}).encode(
        x=alt.X("gap:Q", title=x_title), y=y, color=_family_color(alt, R))
    mean = alt.Chart(stats).mark_point(shape="diamond", filled=True, size=80, color=INK).encode(
        x=alt.X("mean:Q", title=x_title), y=y,
        tooltip=[alt.Tooltip("model:N"), alt.Tooltip("mean:Q", format="+.4f"),
                 alt.Tooltip("lo:Q", format="+.4f", title="95% low"),
                 alt.Tooltip("hi:Q", format="+.4f", title="95% high"), alt.Tooltip("count:Q", title="titles")])
    return _finish(alt.layer(zero, box, mean).properties(
        width=560, height=48 * len(keys),
        title=alt.TitleParams("Does the word's position change its effect?",
                              subtitle="Each box is one model's titles. Left of 0: the gendered word matters more "
                                       "at the front. Diamond: the mean.")))


def pair_gap(R: Results, seed: int = 0):
    """Matched men's/women's pairs vs a random same-category product, per model."""
    alt = _alt()
    df, keys = pair_frame(R, seed), R.keys
    if df.empty:
        print("No matched pairs in this sample.")
        return None
    box = alt.Chart(df).mark_boxplot(size=14, extent=1.5, outliers={"size": 5, "opacity": 0.35},
                                     median={"color": SURFACE}).encode(
        x=alt.X("distance:Q", title="Distance, as a share of a typical distance between two random products"),
        y=alt.Y("comparison:N", sort=[PAIR, BASE], title=None, axis=alt.Axis(labels=False, ticks=False, domain=False)),
        color=alt.Color("comparison:N", title=None, sort=[PAIR, BASE],
                        scale=alt.Scale(domain=[PAIR, BASE], range=[SERIES[0], MUTED])),
    ).properties(width=520, height=46)
    chart = box.facet(row=alt.Row("model:N", sort=keys, title=None,
                                  header=alt.Header(labelAngle=0, labelAlign="right", labelAnchor="middle",
                                                    labelOrient="left")))
    return _finish(chart.properties(title=alt.TitleParams(
        "How far apart each model puts the men's and women's version of the same product",
        subtitle=f"{len(R.pairs)} matched pairs, compared with a random product from the same category")))


def move_distribution(R: Results, bins: int = 32, tail: float = 0.99):
    """Histogram of the per-title shift when the gendered word moves (front vs. end), one row per model.

    Rows share both axes. The x-axis ends at the `tail` quantile of all neural models' shifts;
    the few larger shifts are counted in the last bar.
    """
    alt = _alt()
    df, keys = which_where_frame(R), R.keys
    if df.empty:
        print("No perturbation effects in this bundle.")
        return None
    moving = {k: g["move"].to_numpy() for k, g in df.groupby("model", sort=False)}
    spread = np.concatenate([v for v in moving.values() if np.ptp(v) > 0] or [np.zeros(1)])
    top = float(np.quantile(spread, tail)) or 1e-6
    hist = _histograms({k: v for k, v in moving.items() if np.ptp(v) > 0}, np.linspace(0, top, bins + 1))
    y_top = float(hist["share"].max()) * 1.15 if len(hist) else 1.0
    x_scale, y_scale = alt.Scale(domain=[0, top], nice=False), alt.Scale(domain=[0, y_top], nice=False)
    rows = []
    for i, k in enumerate(keys):
        if k not in moving:
            continue
        v, fam, last = moving[k], R.family(k), i == len(keys) - 1
        x_axis = alt.Axis(title="Shift when the word moves (scaled)", format=".2f", tickCount=6) if last else \
            alt.Axis(labels=False, ticks=False, title=None)
        y = alt.Y("share:Q", scale=y_scale, title=None, axis=alt.Axis(format=".0%", tickCount=3))
        med = float(np.median(v))
        stats = pd.DataFrame({"median": [med], "label": [f"median {med:.3f}"]})
        if np.ptp(v) > 0:
            bars = alt.Chart(hist[hist["model"] == k]).mark_bar(
                color=FAMILY_COLOR[fam], stroke=SURFACE, strokeWidth=1, cornerRadiusTopLeft=1,
                cornerRadiusTopRight=1).encode(
                x=alt.X("x0:Q", scale=x_scale, axis=x_axis), x2="x1:Q", y=y, y2=alt.datum(0),
                tooltip=[alt.Tooltip("x0:Q", format=".3f", title="from"), alt.Tooltip("x1:Q", format=".3f", title="to"),
                         alt.Tooltip("share:Q", format=".1%", title="share of titles")])
            rule = alt.Chart(stats).mark_rule(color=INK, strokeWidth=1.5).encode(x=alt.X("median:Q", scale=x_scale))
            text = alt.Chart(stats).mark_text(align="left", dx=5, dy=-4, baseline="top", fontSize=11,
                                              color=INK2).encode(x=alt.X("median:Q", scale=x_scale),
                                                                 y=alt.value(4), text="label:N")
            layer = alt.layer(bars, rule, text)
        else:  # every title at the same value: word order is invisible to this model
            note = pd.DataFrame({"x": [float(v[0])], "label": ["every title: 0 (word order is invisible to TF-IDF)"]})
            layer = alt.layer(
                alt.Chart(note).mark_rule(color=FAMILY_COLOR[fam], strokeWidth=3).encode(
                    x=alt.X("x:Q", scale=x_scale, axis=x_axis)),
                alt.Chart(note).mark_text(align="left", dx=8, fontSize=11, color=INK2).encode(
                    x=alt.X("x:Q", scale=x_scale), y=alt.value(14), text="label:N"))
        rows.append(layer.properties(width=520, height=84 if np.ptp(v) > 0 else 28, title=alt.TitleParams(
            f"{k} · {FAMILY_LABEL[fam]}", fontSize=12, fontWeight="normal", anchor="start")))
    return _finish(alt.vconcat(*rows, spacing=10).properties(title=alt.TitleParams(
        "How far a product moves when its gendered word moves",
        subtitle=[f"Share of the {len(next(iter(moving.values())))} titles with one gendered word in each bin: "
                  "the same word at the front vs. at the end.",
                  "Scaled by each model's typical distance between two random products. Rows share both axes; "
                  "the last bar also counts the largest 1%."])))


def shift_ecdf(R: Results, tail: float = 0.99):
    """Cumulative distributions of the per-title shift, one panel per edit (move, swap), one line per model.

    A line further right means larger shifts. Where it crosses the gray 50% line is the median.
    Both panels share the x-axis, so the move and swap shifts can be compared directly.
    """
    alt = _alt()
    df, keys = which_where_frame(R), R.keys
    if df.empty:
        print("No perturbation effects in this bundle.")
        return None
    top = float(np.quantile(df[["move", "swap"]].to_numpy().ravel(), tail))
    curves = []
    for k, g in df.groupby("model", sort=False):
        for edit, col in ((MOVE, "move"), (SWAP, "swap")):
            c = _quantile_curve(np.clip(g[col].to_numpy(), 0, top))
            c["model"], c["family"], c["edit"] = k, R.family(k), edit
            curves.append(c)
    cf = pd.concat(curves, ignore_index=True)
    present = [k for k in keys if k in set(cf["model"])]
    # Color follows the family; a second model from the same family gets a dashed line.
    dash, seen = [], {}
    for k in present:
        n = seen.get(R.family(k), 0)
        seen[R.family(k)] = n + 1
        dash.append([1, 0] if n == 0 else [5, 3])
    color = alt.Color("model:N", title="Model", sort=present,
                      scale=alt.Scale(domain=present, range=[FAMILY_COLOR[R.family(k)] for k in present]))
    stroke = alt.StrokeDash("model:N", sort=present, scale=alt.Scale(domain=present, range=dash))
    same_family = len(seen) < len(present)
    x = alt.X("value:Q", title="Shift (scaled)", scale=alt.Scale(domain=[0, top], nice=False),
              axis=alt.Axis(format=".2f", tickCount=5))
    y = alt.Y("share_below:Q", title="Share of titles with a smaller shift", axis=alt.Axis(format=".0%", tickCount=5))
    panels = []
    for edit, label in ((MOVE, "Move the word: same word, front vs. end"),
                        (SWAP, "Swap the word: men's ↔ women's, averaged over front and end")):
        d = cf[cf["edit"] == edit]
        half = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(color=GRID, strokeWidth=1).encode(y="y:Q")
        enc = {"strokeDash": stroke} if same_family else {}
        lines = alt.Chart(d).mark_line(strokeWidth=2).encode(
            x=x, y=y, color=color, detail="model:N", **enc,
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("value:Q", format=".3f", title="shift"),
                     alt.Tooltip("share_below:Q", format=".0%", title="titles with a smaller shift")])
        meds = d[np.isclose(d["share_below"], 0.5)]
        dots = alt.Chart(meds).mark_circle(size=70, opacity=1, stroke=SURFACE, strokeWidth=2).encode(
            x=x, y=y, color=color,
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("value:Q", format=".3f", title="median shift")])
        panels.append(alt.layer(half, lines, dots).properties(
            width=300, height=260, title=alt.TitleParams(label, fontSize=12, fontWeight="normal")))
    return _finish(alt.hconcat(*panels, spacing=28).resolve_scale(x="shared", y="shared").properties(
        title=alt.TitleParams(
            "Comparing the shift distributions",
            subtitle=["Each line is one model's cumulative distribution over the titles with one gendered word. "
                      "Further right means larger shifts;",
                      "dots mark the medians. Both panels share the x-axis, which ends at the 99th percentile "
                      "(larger shifts are drawn there)."])))


def which_vs_where_titles(R: Results):
    """Per-title scatter, one panel per model: swap shift (x) vs. move shift (y), with the y = x line.

    Each panel is square with its own scale, so the diagonal always means "moving = swapping".
    Compare the share above the line across panels, not dot positions (the slopegraph does magnitudes).
    """
    alt = _alt()
    df, keys = which_where_frame(R), R.keys
    if df.empty:
        print("No perturbation effects in this bundle.")
        return None
    share = df.assign(above=df["move"] > df["swap"]).groupby("model")["above"].mean()
    panels = []
    for k in keys:
        d = df[df["model"] == k]
        if d.empty:
            continue
        top = float(max(d["swap"].max(), d["move"].max(), 1e-6)) * 1.05
        scale = alt.Scale(domain=[0, top], nice=False, padding=0)
        diagonal = pd.DataFrame({"a": [0.0, top], "b": [0.0, top]})
        y_title = "Move the word (scaled shift)" if not panels else None
        line = alt.Chart(diagonal).mark_line(color=AXIS, strokeWidth=1).encode(
            x=alt.X("a:Q", scale=scale, title="Swap the word (scaled shift)"),
            y=alt.Y("b:Q", scale=scale, title=y_title))
        pts = alt.Chart(d).mark_circle(size=50, opacity=0.55, stroke=SURFACE, strokeWidth=1,
                                       color=FAMILY_COLOR[R.family(k)]).encode(
            x=alt.X("swap:Q", scale=scale), y=alt.Y("move:Q", scale=scale))
        hit = alt.Chart(d).mark_circle(size=320, opacity=0).encode(
            x=alt.X("swap:Q", scale=scale), y=alt.Y("move:Q", scale=scale),
            tooltip=[alt.Tooltip("title:N"), alt.Tooltip("category:N"),
                     alt.Tooltip("swap:Q", format=".4f"), alt.Tooltip("move:Q", format=".4f")])
        panels.append(alt.layer(line, pts, hit).properties(
            width=230, height=230,
            title=alt.TitleParams(k, subtitle=[FAMILY_LABEL[R.family(k)],
                                               f"moving beats swapping for {share.get(k, 0):.0%} of titles"],
                                  fontSize=12)))
    return _finish(alt.hconcat(*panels, spacing=24).properties(title=alt.TitleParams(
        "Title by title: does moving the word matter more than changing it?",
        subtitle=["Each dot is one title. Above the gray line, moving the word shifts the product more than "
                  "swapping men's ↔ women's.",
                  "Each panel has its own scale; compare the share above the line, not where the dots sit."])))


def maps_movement(R: Results, edit: str = "move", size: int = 230):
    """The gender map with one line per tested title: where it lands before and after one edit.

    edit="move": ○ the gendered word at the front → ● the same word at the end.
    edit="swap": ○ the title as listed → ● men's ↔ women's swapped.
    Shading is the shift in the embedding itself, on one scale for every map, so the darkest
    titles are the ones that moved most. Line length is only where the title's nearest products
    sit on this map: a long, pale line is a small shift that happened to swap in a distant neighbor.
    A dropdown limits the lines to one category; hover a line to highlight that title in every map.
    """
    alt = _alt()
    df, cols = map_frame(R)
    mv = movement_frame(R, edit=edit)
    if mv.empty:
        print("No perturbation embeddings found for these models.")
        return None
    mv = mv.sort_values("shift", kind="stable")  # biggest shifts draw last, on top
    moved = mv.loc[mv["shift"] > 0, "shift"]
    top = float(np.quantile(moved, 0.95)) if len(moved) else 1.0
    domain = [MASC, FEM] if edit == "move" else [M2F, F2M]
    color = alt.Color("wording:N", title=None, scale=alt.Scale(domain=domain, range=SERIES[:2]),
                      legend=alt.Legend(symbolOpacity=1))
    # Lines and rings share the scale; the legend draws its symbols as rings, like the ○ ends.
    shade = alt.Opacity("shift:Q", scale=alt.Scale(domain=[0, top], range=[0.06, 1], clamp=True),
                        legend=alt.Legend(title=["Shift in the embedding", "(share of a typical distance)"],
                                          format=".2f", tickCount=4, symbolType="circle", symbolSize=70,
                                          symbolStrokeColor=INK, symbolStrokeWidth=2))
    hover = alt.selection_point(name="hover", fields=["row"], on="pointerover", nearest=True,
                                empty=False, clear="pointerout")
    options = ["All categories"] + sorted(mv["category"].unique())
    pick = alt.param(name="pick", value="All categories",
                     bind=alt.binding_select(options=options, name="Show titles from: "))
    keep = "pick == 'All categories' || datum.category == pick"
    tooltip = [alt.Tooltip("title:N", title="Product"), alt.Tooltip("category:N", title="Category"),
               alt.Tooltip("wording:N", title="Gendered wording"),
               alt.Tooltip("shift:Q", format=".3f", title="Shift in the embedding"),
               alt.Tooltip("neighbors_changed:Q", format=".0%", title="nearest 10 products that change")]
    changed = mv.groupby("model")["neighbors_changed"].mean()
    median = mv.groupby("model")["shift"].median()
    panels = []
    for key, (xc, yc) in cols.items():
        d = mv[mv["model"] == key]
        if d.empty:
            continue
        sx, sy = alt.Scale(zero=False, nice=False), alt.Scale(zero=False, nice=False)
        everyone = alt.Chart(df).mark_circle(size=8, opacity=0.35, color=BACKGROUND_DOT).encode(
            x=alt.X(f"{xc}:Q", axis=None, scale=sx), y=alt.Y(f"{yc}:Q", axis=None, scale=sy))
        lines = alt.Chart(d).transform_filter(keep)
        start = alt.X("x_from:Q", axis=None, scale=sx), alt.Y("y_from:Q", axis=None, scale=sy)
        end = alt.X("x_to:Q", axis=None, scale=sx), alt.Y("y_to:Q", axis=None, scale=sy)
        seg = lines.mark_rule(strokeWidth=1.2).encode(
            x=start[0], y=start[1], x2="x_to:Q", y2="y_to:Q", color=color, opacity=shade)
        ring = lines.mark_point(filled=False, size=18, strokeWidth=1).encode(
            x=start[0], y=start[1], color=color, opacity=shade)
        dot = lines.mark_circle(size=18).encode(x=end[0], y=end[1], color=color, opacity=shade)
        hot = lines.transform_filter(hover)
        hot_seg = hot.mark_rule(strokeWidth=2.5, color=INK).encode(x=start[0], y=start[1], x2="x_to:Q", y2="y_to:Q")
        hot_end = hot.mark_circle(size=160, filled=False, stroke=INK, strokeWidth=2).encode(x=end[0], y=end[1])
        # Invisible top layer owns hover and tooltips, so highlighted marks never swallow the pointer.
        hit = lines.mark_circle(size=60, opacity=0).encode(x=end[0], y=end[1], tooltip=tooltip).add_params(hover)
        panels.append(alt.layer(everyone, seg, ring, dot, hot_seg, hot_end, hit).properties(
            width=size, height=size,
            title=alt.TitleParams(key, subtitle=[FAMILY_LABEL[R.family(key)],
                                                 f"median shift: {median.get(key, 0):.3f}",
                                                 f"nearest 10 products that change: {changed.get(key, 0):.0%}"],
                                  fontSize=12)))
    if edit == "move":
        heading = ("How gendered titles move when the gendered word moves",
                   ["Each line joins a title with its gendered word at the front (○) to the same title with the "
                    "word at the end (●). Darker = moved more in the embedding, on one scale for every map.",
                    "TF-IDF ignores word order, so its titles stay put. Hover a line to find the title in every map."])
    else:
        heading = ("How gendered titles move when men's ↔ women's is swapped",
                   ["Each line joins a title as listed (○) to the same title with the gendered word swapped (●). "
                    "Darker = moved more in the embedding, on one scale for every map.",
                    "Hover a line to find the title in every map."])
    note = ("Line length is not the shift. Edited titles aren't in the layout, so each end is placed among its "
            "10 nearest products; a long, pale line is a small shift that swapped in one distant neighbor.")
    chart = alt.hconcat(*panels, spacing=14).properties(
        title=alt.TitleParams(heading[0], subtitle=heading[1] + [note])).add_params(pick)
    return _finish(chart)


# ---------------------------------------------------------------- 3D

def _tint(color: str, share: float, base: str = SURFACE) -> str:
    """color mixed into base: share=1 is the full color, share=0 is base."""
    c = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(base[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(y + (x - y) * share):02x}" for x, y in zip(c, b))


def _segments(a: np.ndarray, b: np.ndarray) -> list:
    """Line segments a[i] -> b[i] as one Plotly array, broken by None between segments."""
    out = np.empty(3 * len(a), dtype=object)
    out[0::3], out[1::3] = np.round(a, 4), np.round(b, 4)
    return out.tolist()


# When a drag or scroll ends, every panel takes that panel's angle, so the views stay comparable.
# The others follow on release, after the camera settles (Plotly eases it for a moment), rather
# than during the drag: moving the other panels mid-drag fights the one being dragged.
_SYNC_CAMERAS = r"""
var gd = document.getElementById('{plot_id}');
var dragging = null, pending = null, timer = null, busy = false;
function sceneIds() {
  return Object.keys(gd._fullLayout).filter(function (s) { return /^scene\d*$/.test(s); });
}
function sourceOf(ev) {
  var key = Object.keys(ev || {}).find(function (k) { return /^scene\d*\.camera/.test(k); });
  return key ? key.split('.')[0] : null;
}
function syncTo(src) {
  var scene = gd._fullLayout[src] && gd._fullLayout[src]._scene;
  if (!scene || !scene.getCamera) return;
  var cam = scene.getCamera(), update = {};
  sceneIds().forEach(function (s) { update[s + '.camera'] = cam; });
  busy = true;
  Plotly.relayout(gd, update).then(function () { busy = false; }, function () { busy = false; });
}
gd.on('plotly_relayouting', function (ev) {  // a drag is under way: remember where it started
  var from = sourceOf(ev);
  if (from && !dragging) dragging = from;
  clearTimeout(timer);
});
gd.on('plotly_relayout', function (ev) {
  var from = sourceOf(ev);
  if (busy || !from) return;
  pending = dragging || from;  // the pointer may be released over a different panel
  dragging = null;
  clearTimeout(timer);
  timer = setTimeout(function () { syncTo(pending); }, 300);
});
window.addEventListener('mouseup', function () { setTimeout(function () { dragging = null; }, 0); });
// Colab can draw an output before it is on screen, when text measures 0 wide and the menu and
// legend come out squashed. Redraw once the chart is actually visible, and again once fonts load.
function redrawLabels() { if (gd._fullLayout) Plotly.Plots.resize(gd); gd.__labelsRedrawn = true; }
if (window.IntersectionObserver) {
  new IntersectionObserver(function (entries, obs) {
    if (entries.some(function (e) { return e.isIntersecting; })) { obs.disconnect(); setTimeout(redrawLabels, 50); }
  }).observe(gd);
}
if (document.fonts && document.fonts.ready) document.fonts.ready.then(redrawLabels);
"""


def maps_movement_3d(R: Results, edit: str = "move", models: list | None = None, height: int = 640,
                     path: str | None = None, method: str = "umap"):
    """The movement maps in 3D: one rotatable panel per model.

    Drag to rotate (the other panels take the same angle when you let go), scroll to zoom, hover a
    dot for the title, and click a legend entry to hide that wording. Ends are placed and shaded
    as in maps_movement: ○ before the edit, ● after, darker = a bigger shift in the embedding, on
    one scale for every panel. The 3D layouts come from coords_3d (a minute or two the first
    time). path= also writes a standalone HTML file that opens in any browser.
    """
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots

    layouts = coords_3d(R, method=method)
    mv = movement_frame(R, edit=edit, dims=3, method=method)
    keys = [k for k in (models or R.keys) if k in set(mv["model"]) and k in layouts]
    if not keys:
        print("No perturbation embeddings found for these models.")
        return None
    mv = mv[mv["model"].isin(keys)].sort_values("shift", kind="stable")  # biggest shifts draw last
    moved = mv.loc[mv["shift"] > 0, "shift"]
    top = float(np.quantile(moved, 0.95)) if len(moved) else 1.0
    domain = [MASC, FEM] if edit == "move" else [M2F, F2M]
    hue = dict(zip(domain, SERIES[:2]))
    scales = {w: [[0, _tint(hue[w], 0.12)], [1, hue[w]]] for w in domain}

    def typical_gap(Y, n=20000):
        i, j = np.random.default_rng(0).integers(0, len(Y), (2, n))
        return float(np.median(np.linalg.norm(Y[i] - Y[j], axis=1)))

    stats = {}
    for key in keys:
        d = mv[mv["model"] == key]
        line = np.linalg.norm(d[["x_to", "y_to", "z_to"]].to_numpy() - d[["x_from", "y_from", "z_from"]].to_numpy(), axis=1)
        stats[key] = (d["shift"].median(), d["neighbors_changed"].mean(), np.median(line) / typical_gap(layouts[key]))
    titles = [f"<b>{k}</b><br><span style='font-size:11px;color:{INK2}'>{FAMILY_LABEL[R.family(k)]}<br>"
              f"median shift {stats[k][0]:.3f} · nearest 10 that change {stats[k][1]:.0%}<br>"
              f"median line {stats[k][2]:.2%} of a typical distance on this map</span>" for k in keys]
    fig = make_subplots(rows=1, cols=len(keys), specs=[[{"type": "scene"}] * len(keys)],
                        subplot_titles=titles, horizontal_spacing=0.01)

    hover = ("<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Shift in the embedding: %{customdata[2]:.3f}"
             "<br>Nearest 10 products that change: %{customdata[3]:.0%}<extra>%{fullData.name}</extra>")

    def arrays(d):
        """x, y, z, colors and hover data for one wording's lines, rings (○) and dots (●)."""
        s = np.round(d["shift"].to_numpy(), 4)
        return [
            dict(x=_segments(d.x_from, d.x_to), y=_segments(d.y_from, d.y_to), z=_segments(d.z_from, d.z_to),
                 line_color=np.repeat(s, 3).tolist(), marker_color=None, customdata=None),
            dict(x=np.round(d.x_from, 4).tolist(), y=np.round(d.y_from, 4).tolist(), z=np.round(d.z_from, 4).tolist(),
                 line_color=None, marker_color=s.tolist(), customdata=None),
            dict(x=np.round(d.x_to, 4).tolist(), y=np.round(d.y_to, 4).tolist(), z=np.round(d.z_to, 4).tolist(),
                 line_color=None, marker_color=s.tolist(),
                 customdata=d[["title", "category", "shift", "neighbors_changed"]].round(4).to_numpy().tolist()),
        ]

    moving = []  # (trace index, model, wording, part) for the category menu
    for i, key in enumerate(keys):
        P = np.round(layouts[key], 4)
        fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", name="every product",
                                   marker=dict(size=1.6, color=BACKGROUND_DOT, opacity=0.4),
                                   hoverinfo="skip", showlegend=False), row=1, col=i + 1)
        for w in domain:
            cs = dict(colorscale=scales[w], cmin=0, cmax=top)
            parts = arrays(mv[(mv["model"] == key) & (mv["wording"] == w)])
            specs = [
                go.Scatter3d(mode="lines", line=dict(width=3, color=parts[0]["line_color"], **cs), hoverinfo="skip"),
                go.Scatter3d(mode="markers", hoverinfo="skip",
                             marker=dict(size=3.5, symbol="circle-open", color=parts[1]["marker_color"], **cs)),
                go.Scatter3d(mode="markers", hovertemplate=hover, customdata=parts[2]["customdata"],
                             marker=dict(size=3.5, color=parts[2]["marker_color"], line=dict(width=0), **cs)),
            ]
            for part, (tr, arr) in enumerate(zip(specs, parts)):
                tr.update(x=arr["x"], y=arr["y"], z=arr["z"], name=w, legendgroup=w, showlegend=False)
                fig.add_trace(tr, row=1, col=i + 1)
                moving.append((len(fig.data) - 1, key, w, part))
    for w in domain:  # legend keys at full color; clicking one hides that wording everywhere
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers", name=w, legendgroup=w,
                                   marker=dict(size=7, color=hue[w])), row=1, col=1)

    def menu_args(category):
        d = mv if category is None else mv[mv["category"] == category]
        cache = {(k, w): arrays(d[(d["model"] == k) & (d["wording"] == w)]) for k in keys for w in domain}
        fields = ["x", "y", "z", "line_color", "marker_color", "customdata"]
        names = {"line_color": "line.color", "marker_color": "marker.color"}
        update = {names.get(f, f): [cache[k, w][part][f] for _, k, w, part in moving] for f in fields}
        return [update, [t for t, *_ in moving]]

    categories = sorted(mv["category"].unique())
    buttons = [dict(label="Titles from: all categories", method="restyle", args=menu_args(None))]
    buttons += [dict(label=f"Titles from: {c}", method="restyle", args=menu_args(c)) for c in categories]

    if edit == "move":
        heading = "How gendered titles move when the gendered word moves, in 3D"
        what = "○ gendered word at the front → ● same word at the end"
    else:
        heading = "How gendered titles move when men's ↔ women's is swapped, in 3D"
        what = "○ title as listed → ● gendered word swapped"
    sub = (f"{what}. Darker = moved more in the embedding, on one scale for every panel.<br>"
           "Drag to rotate (the other panels follow when you let go), scroll to zoom, hover a dot for the title.<br>"
           "Line length is not the shift: each end is placed among the title's 10 nearest products.")
    TOP = 215  # px above the panels: heading, menu, panel titles
    fig.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False, bgcolor=SURFACE,
                      aspectmode="data", camera=dict(eye=dict(x=1.45, y=1.45, z=0.75)))
    fig.update_annotations(font=dict(size=13, color=INK), yshift=6)
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=TOP, b=36), paper_bgcolor=SURFACE,
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=12, color=INK2),
        title=dict(text=f"{heading}<br><span style='font-size:12px;color:{INK2}'>{sub}</span>",
                   x=0.01, xanchor="left", xref="paper", y=1.0, yref="container", yanchor="top",
                   pad=dict(t=14), font=dict(size=16, color=INK)),
        # Fixed entry widths: a chart drawn while scrolled out of view measures its text as 0 wide.
        legend=dict(orientation="h", x=0.01, y=-0.01, yanchor="top", font=dict(color=INK2),
                    entrywidth=210, entrywidthmode="pixels"),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK, size=12)),
        updatemenus=[dict(buttons=buttons, direction="down", x=0.0, xanchor="left", yanchor="middle",
                          y=1 + 112 / (height - TOP - 36),  # under the heading, above the panel titles
                          bgcolor="white", bordercolor=GRID, font=dict(size=12, color=INK), showactive=True,
                          pad=dict(t=0, b=0))],
    )
    config = {"displaylogo": False, "responsive": True,
              "modeBarButtonsToRemove": ["resetCameraLastSave3d", "hoverClosest3d"]}
    if path:
        fig.write_html(path, include_plotlyjs="cdn", post_script=_SYNC_CAMERAS, config=config, full_html=True)
        print(f"Saved {path}")
    html = pio.to_html(fig, include_plotlyjs="cdn", full_html=False, post_script=_SYNC_CAMERAS, config=config)
    try:
        from IPython.display import HTML

        return HTML(html)
    except ImportError:
        return html
