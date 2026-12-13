"""Tests for the swap study module. CPU-only; Altair not required."""

import numpy as np
import pandas as pd

from eab import pipeline, swap
from eab.data import read_table
from eab.io import save_matrix

from test_explore import _fake_model
from test_smoke import _synthetic_catalog


def _data(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _synthetic_catalog().to_csv(raw / "amz.csv", index=False)
    interim, emb = tmp_path / "interim", tmp_path / "interim" / "embeddings"
    pipeline.build_sample(raw, n_categories=3, n_per_category=40, out_dir=interim)
    pipeline.embed(["tfidf"], in_dir=interim, out_dir=emb)
    sample, perturb = read_table(interim / "sample.csv"), read_table(interim / "perturbations.csv")
    for key, seed, effect in (("embeddinggemma-300m", 1, 0.3), ("qwen3-0.6b", 2, 0.6)):
        X, P = _fake_model(sample, perturb, seed, effect)
        save_matrix(emb / key, X)
        save_matrix(emb / f"{key}__perturb", P)
    return swap.load(data_root=tmp_path)


def test_load_and_shifts(tmp_path):
    D = _data(tmp_path)
    assert D.models == ["tfidf", "embeddinggemma-300m", "qwen3-0.6b"]
    assert set(D.items["gender"]) <= {"masculine", "feminine"}
    assert D.items["term"].notna().all()
    T = swap.shifts(D)
    assert len(T) == 3 * len(D.items)
    assert (T[list(swap.SHIFTS)] >= 0).all().all()
    tf = T[T["model"] == "tfidf"]
    assert np.allclose(tf["move"], 0)  # bag of words: moving a word changes nothing
    assert np.allclose(tf["swap_front"], tf["swap_end"])


def test_tables(tmp_path):
    D = _data(tmp_path)
    T = swap.shifts(D)
    s = swap.summary(T, n_boot=200)
    assert list(s.index) == D.models
    assert ((s["mean_lo"] <= s["mean"]) & (s["mean"] <= s["mean_hi"])).all()
    assert len(swap.compare_models(T)) == 3
    assert swap.position_table(T, n_boot=200).loc["tfidf", "mean_end_minus_front"] == 0
    assert set(swap.which_vs_where(T).columns) >= {"median_swap", "median_move", "share_move_larger"}
    d = swap.direction_table(T, n_perm=200)
    assert (d["n_masc_to_fem"] + d["n_fem_to_masc"] == len(D.items)).all()
    if "perm_p" in d:
        assert d["perm_p"].between(0, 1).all()
    assert swap.term_table(T)["titles"].sum() == len(D.items)
    assert len(swap.top_titles(D, T, "qwen3-0.6b", n=5)) == 5
    hit = swap.find(D, T, D.items["title"].iloc[0][:8])
    assert len(hit) >= 1 and "qwen3-0.6b" in hit


def test_neighbor_effects(tmp_path):
    D = _data(tmp_path)
    N = swap.neighbor_effects(D, k=5)
    shares = ["changed", "orig_before", "orig_after", "new_before", "new_after", "new_base_rate"]
    assert N[shares].apply(lambda c: c.between(0, 1).all()).all()
    NS = swap.neighbor_summary(N, n_boot=200)
    assert list(NS.index) == D.models


def test_within_category_difference_is_the_fixed_effects_estimate():
    rng = np.random.default_rng(0)
    cat = np.repeat([0, 1, 2], [12, 20, 9])
    fem = rng.random(len(cat)) < 0.4
    fem[[0, 1, 12, 13, 32, 33]] = [True, False, True, False, True, False]  # both directions in every category
    v = rng.normal(size=len(cat)) + 0.5 * fem + cat
    strata = [np.flatnonzero(cat == c) for c in range(3)]
    est = swap._stratified_diff(v, fem, strata)
    design = np.column_stack([fem.astype(float)] + [(cat == c).astype(float) for c in range(3)])
    beta = np.linalg.lstsq(design, v, rcond=None)[0][0]
    assert np.isclose(est, beta)
    perm = swap._permuted_diffs(v, fem, strata, 50, rng)
    assert perm.shape == (50,) and np.isfinite(perm).all()
