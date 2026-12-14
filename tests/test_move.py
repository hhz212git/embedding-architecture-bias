"""Tests for the move study module. CPU-only; Altair not required."""

import numpy as np

from eab import move

from test_swap import _data


def test_tfidf_is_the_control_and_tables_have_every_model(tmp_path):
    D = _data(tmp_path)
    T = move.shifts(D)
    s = move.summary(T, n_boot=200)
    assert s.loc["tfidf", "share_zero"] == 1.0 and s.loc["tfidf", "mean"] == 0
    assert list(s.index) == D.models
    c = move.compare_models(T)
    assert len(c) == 3 and c["share_a_larger"].between(0, 1).all()
    g = move.gender_table(T, n_perm=200)
    assert (g["n_masc"] + g["n_fem"] == len(D.items)).all()
    assert move.term_table(T)["titles"].sum() == len(D.items)
    assert len(move.top_titles(D, T, "qwen3-0.6b", n=4)) == 4
    assert {"front", "end"} <= set(move.find(D, T, D.items["title"].iloc[0][:6]).columns)


def test_neighbors_and_length(tmp_path):
    D = _data(tmp_path)
    T = move.shifts(D)
    N = move.neighbor_effects(D, k=5)
    assert (N.loc[N["model"] == "tfidf", "changed"] == 0).all()  # same words: same neighbors
    NS = move.neighbor_summary(N, n_boot=200)
    parts = NS[["none", "one", "two", "three_or_more"]].sum(axis=1)
    assert np.allclose(parts, 1)
    L = move.length_table(T)
    assert L["titles"].iloc[:-1].sum() == len(D.items)


def test_length_bins_cover_every_title():
    import pandas as pd

    n = pd.Series([2, 3, 5, 8, 8, 9, 12, 15, 20, 31, 40])
    b = move.length_bins(n, q=4)
    assert b.notna().all() and b.cat.categories.size <= 4


def _toy_shifts(n=200, seed=0):
    """Two models on the same titles; b shifts about three times as far as a."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    a = rng.lognormal(-4.5, 0.5, n)
    b = a * 3 * rng.lognormal(0, 0.3, n)
    T = pd.DataFrame({"model": ["embeddinggemma-300m"] * n + ["qwen3-0.6b"] * n,
                      "item_id": [f"i{i}" for i in range(n)] * 2,
                      "category": (["c1", "c2"] * (n // 2)) * 2,
                      "move": np.concatenate([a, b])})
    T["model"] = pd.Categorical(T["model"], categories=["embeddinggemma-300m", "qwen3-0.6b"], ordered=True)
    return T


def test_significance_detects_a_real_gap():
    S = move.significance(_toy_shifts(), n_boot=500, n_perm=500)
    assert len(S) == 5
    tests = S["p_value"].dropna()
    assert (tests < 0.01).all() and (tests > 0).all()
    assert "median ratio" in S.loc["bootstrap, 500 resamples (paired)", "effect"]
    C = move.category_check(_toy_shifts())
    assert C.attrs["categories_b_larger"] == 2


def test_significance_finds_nothing_when_models_agree():
    T = _toy_shifts()
    T.loc[T["model"] == "qwen3-0.6b", "move"] = T.loc[T["model"] == "embeddinggemma-300m", "move"].to_numpy()
    S = move.significance(T, n_boot=200, n_perm=200)
    assert S.loc["permutation test, 200 sign flips (paired)", "p_value"] == 1.0
    assert move._rank_biserial(np.zeros(5)) != move._rank_biserial(np.zeros(5))  # NaN when nothing differs


def test_robustness_runs_on_the_pipeline_output(tmp_path):
    D = _data(tmp_path)
    R = move.robustness(D, move.shifts(D), k=5)
    assert len(R) == 4 and R["share_b_larger"].between(0, 1).all()


def test_move_study_leaves_tfidf_out_by_default(tmp_path):
    _data(tmp_path)  # writes the sample and embeddings for tfidf and both neural models
    assert move.load(data_root=tmp_path).models == ["embeddinggemma-300m", "qwen3-0.6b"]
    assert "tfidf" in move.load(data_root=tmp_path, models=["tfidf", "qwen3-0.6b"]).models


def test_search_ranks_both_catalogs(tmp_path):
    D = _data(tmp_path)
    key = "qwen3-0.6b"
    Q = np.asarray(D.X[key])[:3]  # three products as stand-in queries
    R = move.search(D, key, Q, k=5)
    for v in ("front", "end"):
        top, rank = R[v]["top"], R[v]["rank"]
        assert top.shape == (3, 5)
        assert (rank[np.arange(3)[:, None], top] == np.arange(5)).all()  # rank and top agree
    assert len(move.results_changed(R)) == 3
    C = move.catalog(D, key, "front")
    assert np.allclose(np.linalg.norm(C, axis=1), 1, atol=1e-5)


def test_search_quality_and_query_cache(tmp_path):
    D = _data(tmp_path)
    key = "qwen3-0.6b"
    Q = np.asarray(D.X[key])[:2]
    R = move.search(D, key, Q, k=5)
    qs = ["Men's watch", "Gifts for her"]
    S = move.search_quality(D, R, qs, allowed=[{"x"}, {D.sample["category"].iloc[0]}])
    assert list(S["gender"]) == ["masculine", "feminine"]
    assert (S[["same_front", "opposite_front", "off_topic_front"]] <= 5).all().all()
    assert S.loc[0, "off_topic_front"] == 5  # no product is in category "x"
    move.save_query_embeddings(key, qs, Q, root=tmp_path)
    assert np.allclose(move.load_query_embeddings(key, qs[::-1], root=tmp_path), Q[::-1])
    assert move.load_query_embeddings(key, ["something else"], root=tmp_path) is None
    move.save_query_embeddings(key, ["Women's ring"], Q[:1], root=tmp_path)  # adds, keeps the rest
    assert len(move.load_query_embeddings(key, None, root=tmp_path)[0]) == 3
