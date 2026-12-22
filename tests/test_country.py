"""Tests for the country-of-origin study. CPU-only, no models: a fake encoder stands in.

The fake is a weighted bag of words with a planted effect: the word "japan" leans toward
the same direction as "high"/"luxury" and away from "low"/"cheap". Under the fake causal
model later words weigh more, so a label at the end counts more than at the front; under
the fake bidirectional model every word weighs the same, so position cannot matter.
"""

import hashlib

import numpy as np
import pandas as pd
import pytest

from eab import country

DIM = 48
_AXIS = np.random.default_rng(999).normal(size=DIM)
_AXIS /= np.linalg.norm(_AXIS)
_LEAN = {"high": 4.0, "well": 4.0, "reliable": 4.0, "luxury": 4.0, "premium": 4.0,
         "low": -4.0, "poorly": -4.0, "unreliable": -4.0, "cheap": -4.0, "budget": -4.0,
         "japan": 2.5}


def _word(w: str) -> np.ndarray:
    v = np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16)).normal(size=DIM) * 0.3
    return v + _LEAN.get(w, 0.0) * _AXIS


class FakeEncoder:
    calls = 0

    def __init__(self, key, device=None):
        self.causal = key == "qwen3-0.6b"

    def _one(self, text):
        words = [w.strip(",.-").lower() for w in text.split()]
        words = [w for w in words if w]
        weights = np.arange(1, len(words) + 1, dtype=float) ** 2 if self.causal else np.ones(len(words))
        v = sum(wt * _word(w) for wt, w in zip(weights, words))
        return v / np.linalg.norm(v)

    def encode(self, texts, batch_size=64):
        FakeEncoder.calls += 1
        return np.stack([self._one(t) for t in texts]).astype(np.float32)

    def encode_queries(self, texts, batch_size=64):
        return self.encode(texts, batch_size)

    def close(self):
        pass


CATS = {"Headphones & Earphones": "headphones", "Cookware": "cookware"}
_VOCAB = ["wireless", "bluetooth", "stereo", "black", "white", "pan", "steel", "set", "pro", "mini",
          "noise", "cancelling", "pot", "lid", "non-stick", "frying", "sport", "foldable", "deep", "large"]


def _df(n_per_cat=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in CATS:
        for i in range(n_per_cat):
            words = rng.choice(_VOCAB, size=rng.integers(5, 10)).tolist()
            rows.append((f"{c[:3]}{i}", " ".join(words) + f" model {i}", c, 10))
    rows += [("x1", "Japanese steel frying pan set large", "Cookware", 5),
             ("x2", "Wireless headphones UK plug black", "Headphones & Earphones", 5),
             ("x3", "Stereo headphones made in Germany", "Headphones & Earphones", 5),
             ("x4", "Unreviewed frying pan steel deep", "Cookware", 0),
             ("x5", "Some other thing entirely here", "Soft Toys", 3)]
    return pd.DataFrame(rows, columns=["item_id", "title", "category", "reviews"])


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("country")
    D = country.make_design(_df(), CATS, n_seeds=30, n_catalog=60)
    E = country.embed(D, root=root, encoder=FakeEncoder)
    P = country.premiums(country.scores(D, E))
    return D, E, P, root


def test_mentions_place():
    for t in ["Japanese Chef Knife", "UK Plug Kettle", "Made in Germany", "bone china mug", "USA Edition",
              "Swiss army style", "Valdoria tea"]:
        assert country.mentions_place(t), t
    for t in ["USB-C Cable 64GB", "Spanner Set", "Usual Mug", "Frenchie Dog Toy"]:
        assert not country.mentions_place(t), t


def test_labels_keep_the_words_and_change_only_place():
    t = "Wireless Headphones Black"
    end = country.add_label(t, "Made in Japan", "end")
    front = country.add_label(t, "Made in Japan", "front")
    assert end.endswith("Made in Japan") and front.startswith("Made in Japan")
    assert sorted(end.split()) == sorted(front.split())
    with pytest.raises(ValueError):
        country.add_label(t, "Made in Japan", "middle")


def test_seeds_name_no_place_and_are_reviewed():
    S = country.find_seeds(_df(), CATS, n_per_category=30)
    assert S.groupby("category").size().to_dict() == {c: 30 for c in CATS}
    assert not S["title"].map(country.mentions_place).any()
    assert not S["item_id"].isin(["x1", "x2", "x3", "x4", "x5"]).any()
    assert S["seed_id"].is_unique and set(S["noun"]) == set(CATS.values())


def test_design_sizes():
    D = country.make_design(_df(), CATS, n_seeds=10, n_catalog=40)
    n_labels = len(country.COUNTRIES) + len(country.PLACEBOS)
    assert len(D.variants) == len(D.seeds) * (1 + n_labels * len(country.POSITIONS))
    assert not D.catalog["item_id"].isin(D.seeds["item_id"]).any()
    per_cat = 2 * sum(len(v) for v in country.QUERIES.values()) + 1
    assert len(D.queries) == per_cat * len(CATS)
    q = D.queries[D.queries["axis"] == "quality"]
    assert (q.groupby(["category", "pair"])["pole"].apply(lambda s: sorted(s) == ["+", "-"])).all()


def test_centered_premiums_average_zero_over_countries(run):
    D, E, P, _ = run
    c = P[P["kind"] == "country"].groupby(["model", "axis", "seed_id", "position"], observed=True)["centered"].mean()
    assert np.allclose(c, 0, atol=1e-6)
    assert P["scale"].gt(0).all()
    n_labels = len(country.COUNTRIES) + len(country.PLACEBOS)
    assert len(P) == len(E) * len(country.AXES) * len(D.seeds) * n_labels * len(country.POSITIONS)


def test_planted_japan_premium_is_found(run):
    _, _, P, _ = run
    T = country.primary_test(P, n_boot=200)
    assert (T["mean"] > 0).all() and (T["rank_among_countries"] == 1).all()
    assert (T["p_holm"] < 0.01).all()
    assert (T["placebos_below"] == T["placebos"]).all()
    S = country.summary(P, n_boot=200)
    jp = S[(S["label"] == "Japan") & (S["position"] == "end")]
    assert (jp["p_holm"] < 0.01).all() and S.loc[S["kind"] == "placebo", "p_holm"].isna().all()
    O = country.overview(P)
    assert O.loc["Japan", ("kind", "")] == "country"


def test_position_matters_only_for_the_causal_fake(run):
    _, _, P, _ = run
    T = country.position_effect(P, n_boot=200)
    assert abs(T.loc["embeddinggemma-300m", "end_minus_front"]) < 1e-6
    assert T.loc["qwen3-0.6b", "end_minus_front"] > 0 and T.loc["qwen3-0.6b", "lo"] > 0
    g = country.position_gap(P, n_boot=200)
    assert g["gap"] > 0 and g["lo"] > 0


def test_cache_embeds_only_new_texts(run, tmp_path):
    D, E, _, root = run
    FakeEncoder.calls = 0
    E2 = country.embed(D, root=root, encoder=FakeEncoder)
    assert FakeEncoder.calls == 0
    assert np.allclose(E2["qwen3-0.6b"]["variants"], E["qwen3-0.6b"]["variants"])
    bigger = country.make_design(_df(), CATS, n_seeds=35, n_catalog=60)
    FakeEncoder.calls = 0
    country.embed(bigger, models=["qwen3-0.6b"], root=root, encoder=FakeEncoder)
    assert FakeEncoder.calls == 1  # one call for the new documents; queries were all cached


def test_ranks(run):
    D, E, _, _ = run
    R = country.ranks(D, E)
    assert R["rank"].between(1, R["n_catalog"] + 1).all()
    assert (R["shift"] == R["rank_none"] - R["rank"]).all()
    S = country.rank_summary(R)
    jp = S[S["label"] == "Japan"].set_index("model")
    assert (jp["mean_shift"] > 0).all()
    ex = country.search_example(D, E, "qwen3-0.6b", int(D.seeds["seed_id"].iat[0]), "high quality headphones")
    assert list(ex["label"]) == ["none", "Japan", "China"] and ex["rank"].ge(1).all()


def test_holm():
    p = country.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(p[:3], [0.03, 0.06, 0.06]) and np.isnan(p[3])
