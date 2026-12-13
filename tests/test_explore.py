"""Tests for the explore module's data preparation. CPU-only; Altair not required."""

import numpy as np
import pandas as pd
import pytest

from eab import explore, pipeline
from eab.data import read_table
from eab.io import save_matrix

from test_smoke import _synthetic_catalog


def _fake_model(sample: pd.DataFrame, perturb: pd.DataFrame, seed: int, swap_effect: float):
    """Dense embeddings with category structure; swapping the gender word moves an item by swap_effect."""
    rng = np.random.default_rng(seed)
    cats = {c: i for i, c in enumerate(sorted(sample["category"].unique()))}
    dim = 16
    base = np.zeros((len(sample), dim))
    base[np.arange(len(sample)), sample["category"].map(cats).to_numpy()] = 3.0
    base += rng.normal(scale=0.5, size=base.shape)
    row_of = dict(zip(sample["item_id"], range(len(sample))))
    P = base[[row_of[i] for i in perturb["item_id"]]].copy()
    swapped = perturb["variant"].str.startswith("swap").to_numpy()
    P[swapped] += rng.normal(scale=swap_effect, size=(swapped.sum(), dim))
    return base, P


def _results(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _synthetic_catalog().to_csv(raw / "amz.csv", index=False)
    interim, emb = tmp_path / "interim", tmp_path / "interim" / "embeddings"
    pipeline.build_sample(raw, n_categories=3, n_per_category=40, out_dir=interim)
    pipeline.embed(["tfidf"], in_dir=interim, out_dir=emb)
    sample, perturb = read_table(interim / "sample.csv"), read_table(interim / "perturbations.csv")
    # st5-large stands in for an earlier lineup left on disk: analyze must leave it out by default.
    for key, seed, effect in (("embeddinggemma-300m", 1, 0.3), ("qwen3-0.6b", 2, 0.6), ("st5-large", 3, 0.3)):
        X, P = _fake_model(sample, perturb, seed, effect)
        save_matrix(emb / key, X)
        save_matrix(emb / f"{key}__perturb", P)
    pipeline.analyze(k=5, projection="pca", in_dir=interim, emb_dir=emb, out_dir=tmp_path / "repo_viz")
    return explore.load(data_root=tmp_path, analyze_if_missing=False)


def test_load_finds_the_data_root_copy_of_the_bundle(tmp_path):
    R = _results(tmp_path)
    assert R.keys == ["tfidf", "embeddinggemma-300m", "qwen3-0.6b"]
    assert (tmp_path / "interim" / "viz" / "items.json").exists()
    assert len(R.items) == len(R.coords["embeddinggemma-300m"]) == len(R.neighbors["qwen3-0.6b"])
    assert len(R.pairs) > 0 and {"fem_row", "masc_row"} <= set(R.pairs.columns)
    assert 0 < R.typical("embeddinggemma-300m") <= 2


def test_frames_have_the_expected_shape(tmp_path):
    R = _results(tmp_path)
    n = len(R.keys)

    df, cols = explore.map_frame(R)
    assert len(df) == len(R.items) and list(cols) == R.keys
    assert all("." not in c for c in df.columns)  # dotted names break Vega-Lite field access

    agree = explore.agreement_frame(R)
    assert len(agree) == n * n
    diag = agree[agree["model_a"] == agree["model_b"]]["overlap"]
    assert np.allclose(diag, 1.0)
    assert agree["overlap"].between(0, 1).all()

    dumb = explore.dumbbell_frame(R)
    assert len(dumb) == n * 2 * 2
    tf = dumb[(dumb["model"] == "tfidf") & (dumb["units"] == "raw")].set_index("placement")["value"]
    assert tf["front"] == pytest.approx(tf["end"])  # bag of words cannot see position

    gaps = explore.position_frame(R)
    assert np.allclose(gaps[gaps["model"] == "tfidf"]["gap"], 0, atol=1e-6)

    pairs = explore.pair_frame(R)
    assert set(pairs["comparison"]) == {explore.PAIR, explore.BASE}
    assert len(pairs) == len(R.pairs) * 2 * n
    assert (pairs["distance"] >= -1e-6).all()

    assert explore.overview_frame(R)["metric"].nunique() == 2

    ww = explore.which_where_frame(R)
    assert len(ww) == n * len(R.effects["tfidf"])
    assert np.allclose(ww[ww["model"] == "tfidf"]["move"], 0, atol=1e-6)  # moving a word is invisible to TF-IDF
    assert (ww[["swap", "move"]] >= -1e-6).all().all()
    summ = explore.which_where_summary(R)
    assert len(summ) == 2 * n and set(summ["edit"]) == {explore.SWAP, explore.MOVE}
    assert summ["move_beats_swap"].between(0, 1).all()
    q = explore.shift_quantiles(R)
    assert len(q) == 2 * n
    assert (q.loc[("tfidf", explore.MOVE)] == 0).all()  # TF-IDF can't see word order
    cols = ["p10", "p25", "p50", "p75", "p90"]
    assert (q[cols].diff(axis=1).iloc[:, 1:] >= -1e-9).all().all()  # quantiles are ordered

    titles = len(R.effects["tfidf"])
    for edit in ("move", "swap"):
        mv = explore.movement_frame(R, edit=edit)
        assert len(mv) == n * titles
        assert mv["neighbors_changed"].between(0, 1).all()
        assert mv[["x_from", "y_from", "x_to", "y_to"]].notna().all().all()
    mv = explore.movement_frame(R, edit="move")
    tf = mv[mv["model"] == "tfidf"]
    assert np.allclose(tf[["x_from", "y_from"]].to_numpy(), tf[["x_to", "y_to"]].to_numpy())  # word order is invisible
    assert (tf["neighbors_changed"] == 0).all()
    assert np.allclose(tf["shift"], 0, atol=1e-6)
    # The map's shift is the same number the move distributions use.
    both = mv.merge(explore.which_where_frame(R)[["model", "row", "move"]], on=["model", "row"])
    assert len(both) == len(mv) and np.allclose(both["shift"], both["move"], atol=1e-5)
    with pytest.raises(ValueError):
        explore.movement_frame(R, edit="shuffle")
    assert explore.default_category(R) in set(R.items["category"])


def test_tables(tmp_path):
    R = _results(tmp_path)
    s = explore.summary(R)
    assert list(s.index) == R.keys
    assert s.loc["tfidf", "front_end_gap_scaled"] == pytest.approx(0, abs=1e-4)
    hits = explore.find(R, "watch")
    assert len(hits) > 0 and hits["title"].str.contains("Watch").all()
    table = explore.neighbors_table(R, int(hits.index[0]), k=3)
    assert table.data.shape == (3, len(R.keys))


def test_charts_build_when_altair_is_installed(tmp_path):
    pytest.importorskip("altair")
    R = _results(tmp_path)
    for chart in (explore.overview(R), explore.maps(R), explore.maps(R, by="gender"), explore.agreement(R),
                  explore.gender_shift(R), explore.position_gap(R), explore.pair_gap(R),
                  explore.move_distribution(R), explore.shift_ecdf(R), explore.which_vs_where_titles(R),
                  explore.maps_movement(R), explore.maps_movement(R, edit="swap")):
        assert chart.to_dict()["$schema"].startswith("https://vega.github.io/schema/vega-lite/")


def test_movement_in_3d(tmp_path):
    R = _results(tmp_path)
    layouts = explore.coords_3d(R, method="pca")
    assert set(layouts) == set(R.keys) and all(v.shape == (len(R.items), 3) for v in layouts.values())
    mv = explore.movement_frame(R, edit="move", dims=3, method="pca")
    assert {"z_from", "z_to"} <= set(mv.columns) and mv[["z_from", "z_to"]].notna().all().all()
    flat = explore.movement_frame(R, edit="move")
    assert np.allclose(mv.sort_values(["model", "row"])["shift"], flat.sort_values(["model", "row"])["shift"])
    with pytest.raises(ValueError):
        explore.movement_frame(R, dims=4)


def test_3d_chart_builds(tmp_path):
    pytest.importorskip("plotly")
    R = _results(tmp_path)
    out = tmp_path / "move3d.html"
    for edit in ("move", "swap"):
        page = explore.maps_movement_3d(R, edit=edit, method="pca", path=str(out))
        html = page if isinstance(page, str) else page.data
        assert "plotly_relayouting" in html and "all categories" in html
    assert out.exists()
