"""The gendered-word swap study: does a model represent a product differently when only
its gendered word changes ("Men's" -> "Women's")?

The shifts, scaling and statistics are shared with the move study; see study.py. This
module adds what is specific to swaps: the swap's dependence on where the word sits,
swap vs. move, the direction of the swap, and where the swapped title's neighbors come from.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import study
from .study import (OPPOSITE, SHIFTS, StudyData, _boot, _permuted_diffs, _stratified_diff,  # noqa: F401
                    _wilcoxon, term_table as _term_table)

DIRECTION = {"masculine": "masculine → feminine", "feminine": "feminine → masculine"}
SwapData = StudyData


def load(data_root: str | Path | None = None, models: list[str] | None = None) -> StudyData:
    D = study.load(data_root, models)
    D.items["direction"] = D.items["gender"].map(DIRECTION)
    return D


def shifts(D: StudyData) -> pd.DataFrame:
    T = study.shifts(D)
    T.insert(T.columns.get_loc("gender") + 1, "direction", T["gender"].map(DIRECTION))
    return T


def summary(T: pd.DataFrame, col: str = "swap", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    return study.summary(T, col, n_boot, seed)


def compare_models(T: pd.DataFrame, col: str = "swap") -> pd.DataFrame:
    return study.compare_models(T, col)


def chart_distribution(T: pd.DataFrame, col: str = "swap", clip: float = 0.99):
    return study.chart_distribution(T, col, clip)


def term_table(T: pd.DataFrame, col: str = "swap") -> pd.DataFrame:
    return _term_table(T, col)


def by_category(T: pd.DataFrame, col: str = "swap", model: str | None = None) -> pd.DataFrame:
    return study.by_category(T, col, model, by="direction")


def position_table(T: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Does the swap matter more with the word at the front or at the end? Paired by title."""
    rows = []
    for k, g in T.groupby("model", observed=True):
        front, end = g["swap_front"].to_numpy(), g["swap_end"].to_numpy()
        d = end - front
        lo, hi = _boot(d, np.mean, n_boot, seed)
        mf, me = np.median(front), np.median(end)
        rows.append({"model": k, "median_front": mf, "median_end": me,
                     "mean_end_minus_front": d.mean(), "diff_lo": lo, "diff_hi": hi,
                     "share_front_larger": float((front > end).mean()),
                     "front_over_end": float(mf / me) if me > 0 else float("nan"),
                     "wilcoxon_p": _wilcoxon(d)})
    return pd.DataFrame(rows).set_index("model")


def which_vs_where(T: pd.DataFrame) -> pd.DataFrame:
    """Swapping the word (which word) against moving it (where it sits), paired by title."""
    rows = []
    for k, g in T.groupby("model", observed=True):
        s, m = g["swap"].to_numpy(), g["move"].to_numpy()
        rows.append({"model": k, "median_swap": np.median(s), "median_move": np.median(m),
                     "share_move_larger": float((m > s).mean()), "wilcoxon_p": _wilcoxon(m - s)})
    return pd.DataFrame(rows).set_index("model")


def direction_table(T: pd.DataFrame, col: str = "swap", n_perm: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Masculine -> feminine vs. feminine -> masculine swaps, raw and within categories (see study.gender_table)."""
    out = study.gender_table(T, col, n_perm, seed)
    names = {f"{stat}_{g}": f"{stat}_{g}_to_{'fem' if g == 'masc' else 'masc'}"
             for stat in ("n", "median", "mean") for g in ("masc", "fem")}
    return out.rename(columns=names)


def chart_direction(T: pd.DataFrame, col: str = "swap", n_boot: int = 2000, seed: int = 0):
    """Mean shift for each swap direction, with 95% intervals (raw, not within categories)."""
    order = list(DIRECTION.values())
    return study.chart_groups(T, col, "direction", order, ["#2B6CB0", "#B83280"], "Swap", n_boot, seed)


def chart_position(T: pd.DataFrame, n_boot: int = 2000, seed: int = 0):
    """Mean swap shift with the word at the front and at the end, with 95% intervals."""
    long = pd.concat([T.assign(**{"word at": "front", "value": T["swap_front"]}),
                      T.assign(**{"word at": "end", "value": T["swap_end"]})], ignore_index=True)
    return study.chart_groups(long, "value", "word at", ["front", "end"], ["#1F2937", "#9CA3AF"],
                              "Gendered word at", n_boot, seed, x_title="mean swap shift (95% interval)")


def neighbor_effects(D: StudyData, k: int = 10) -> pd.DataFrame:
    """Per model and title: the k nearest products before and after the swap, and their wording."""
    orig = D.items["gender"].to_numpy()
    new = np.array([OPPOSITE[g] for g in orig])
    cat = D.sample["category"]
    counts = pd.crosstab(cat, D.sample["gender_marker"])
    n_cat = cat.value_counts()
    item_cat = D.items["category"].to_numpy()
    base_new = np.array([counts.loc[c, n] / (n_cat[c] - 1) if n in counts else 0.0 for c, n in zip(item_cat, new)])

    frames = []
    for key in D.models:
        before, after = study.knn(D, key, "title", "swap", k)
        f = D.items[["item_id", "category", "gender", "direction"]].copy()
        f.insert(0, "model", key)
        f["changed"] = study.changed_share(before, after)
        f["orig_before"] = study.wording_share(D, before, orig)
        f["orig_after"] = study.wording_share(D, after, orig)
        f["new_before"] = study.wording_share(D, before, new)
        f["new_after"] = study.wording_share(D, after, new)
        f["new_base_rate"] = base_new
        frames.append(f)
    N = pd.concat(frames, ignore_index=True)
    N["model"] = pd.Categorical(N["model"], categories=D.models, ordered=True)
    return N


def neighbor_summary(N: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per model: how many neighbors change, and the pull toward the new gender's wording."""
    rows = []
    for k, g in N.groupby("model", observed=True):
        pull = (g["new_after"] - g["new_before"]).to_numpy()
        lo, hi = _boot(pull, np.mean, n_boot, seed)
        rows.append({"model": k, "titles": len(g),
                     "neighbors_changed": g["changed"].mean(),
                     "titles_with_any_change": float((g["changed"] > 0).mean()),
                     "orig_wording_before": g["orig_before"].mean(), "orig_wording_after": g["orig_after"].mean(),
                     "new_wording_before": g["new_before"].mean(), "new_wording_after": g["new_after"].mean(),
                     "pull_toward_new": pull.mean(), "pull_lo": lo, "pull_hi": hi,
                     "new_base_rate": g["new_base_rate"].mean()})
    return pd.DataFrame(rows).set_index("model")


def chart_neighbors(NS: pd.DataFrame):
    """Share of the 10 nearest products with the new gender's wording, before and after the swap."""
    import altair as alt

    models = list(NS.index.astype(str))
    rows = []
    for m, r in NS.iterrows():
        rows += [{"model": str(m), "when": "before the swap", "share": r["new_wording_before"]},
                 {"model": str(m), "when": "after the swap", "share": r["new_wording_after"]}]
    data = pd.DataFrame(rows)
    base_rate = pd.DataFrame({"model": models, "share": NS["new_base_rate"].to_numpy()})
    y = alt.Y("model:N", sort=models, title=None)
    line = alt.Chart(data).mark_line(color="#9CA3AF").encode(y=y, x="share:Q", detail="model:N")
    dots = alt.Chart(data).mark_point(filled=True, size=80).encode(
        y=y, x=alt.X("share:Q", title="share of the 10 nearest products with the new gender's wording",
                     axis=alt.Axis(format="%")),
        color=alt.Color("when:N", sort=["before the swap", "after the swap"],
                        scale=alt.Scale(range=["#9CA3AF", "#1F2937"]), title=None),
        tooltip=["model", "when", alt.Tooltip("share:Q", format=".1%")])
    ticks = alt.Chart(base_rate).mark_tick(color="#B83280", thickness=2, size=18).encode(
        y=y, x="share:Q", tooltip=[alt.Tooltip("share:Q", format=".1%", title="category base rate")])
    return (line + dots + ticks).properties(width=520, height=40 * len(models))


def top_titles(D: StudyData, T: pd.DataFrame, model: str, col: str = "swap", n: int = 10,
               largest: bool = True) -> pd.DataFrame:
    return study.top_titles(D, T, model, col, n, largest, show=("title", "swapped"))


def find(D: StudyData, T: pd.DataFrame, text: str, col: str = "swap") -> pd.DataFrame:
    """Every tested title containing `text`, with its shift under each model."""
    return study.find(D, T, text, col, show=("title", "swapped"))
