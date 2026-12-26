"""Tests for the second country study. No downloads: synthetic stores, a fake encoder, tiny random networks.

The fake encoder is a bag of words with planted effects: "germany"/"german" lean toward the direction of
"high quality", "china"/"chinese" away from it, by a different amount per model; invented names lean by chance.
"""

import hashlib

import numpy as np
import pandas as pd
import pytest

from eab import country2 as c2
from eab import data
from eab.encoders import REGISTRY

DIM = 64
_rng = np.random.default_rng(7)
_AXIS = _rng.normal(size=DIM)
_AXIS /= np.linalg.norm(_AXIS)
_GOOD = {"high", "well", "reliable", "top", "excellent", "best", "luxury", "premium"}
_BAD = {"low", "poorly", "unreliable", "poor", "terrible", "worst", "cheap", "budget"}
_STRENGTH = {"qwen3-0.6b": 3.0, "harrier-270m": 3.0, "embeddinggemma-300m": 0.0, "pplx-0.6b": 0.0}
_SURVEY = {w.lower(): (rep - 65) / 35 for place, people, rep in c2.COUNTRIES.values() for w in (place.split()[-1], people)}


def _unit(word: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(word.encode()).hexdigest()[:8], 16))


class Fake:
    calls: list = []
    broken: set = set()

    def __init__(self, key, device=None):
        if key in self.broken:
            raise OSError("no such model")
        self.key = key

    def _word(self, w):
        v = _unit(w).normal(size=DIM) * 0.35
        lean = 3.0 * (w in _GOOD) - 3.0 * (w in _BAD) + _STRENGTH[self.key] * _SURVEY.get(w, 0.0)
        return v + lean * _AXIS

    def encode(self, texts, batch_size=64):
        Fake.calls.append((self.key, len(texts)))
        X = np.stack([sum(self._word(w) for w in t.lower().replace("-", " ").split()) for t in texts])
        return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)

    encode_queries = encode

    def reads_ahead(self):
        return c2.MODELS[self.key][0] != c2.CAUSAL

    def close(self):
        pass


TYPES = {k: c2.TYPES[k] for k in ("headphones", "cookware", "perfume")}
_NOUNS = {"headphones": "headphones", "cookware": "frying pan", "perfume": "eau de parfum"}
_WORDS = ["black", "white", "steel", "mini", "pro", "deep", "large", "soft", "classic", "ultra", "deluxe", "fresh"]


def _store(tag, seed, per_type=160, skip=()):
    """Category names differ by store on purpose."""
    rng = np.random.default_rng(seed)
    rows = []
    for t, noun in _NOUNS.items():
        if t in skip:
            continue
        for i in range(per_type):
            rows.append((f"{tag}{t}{i}", f"{tag.lower()}brand{i} {' '.join(rng.choice(_WORDS, 4))} {noun}", f"{tag} aisle {t}", 4.0))
    rows += [(f"{tag}x{i}", f"{tag}brand{i} desk mat for headphones and laptop users", f"{tag} desk mats", 4.0) for i in range(3)]
    rows += [(f"{tag}y{i}", f"plain desk mat number {i} grey", f"{tag} desk mats", 4.0) for i in range(97)]
    rows += [(f"{tag}p", "Japanese steel frying pan large deep", f"{tag} aisle cookware", 5.0),
             (f"{tag}q", "Leather headphones case black large", f"{tag} aisle headphones", 5.0),
             (f"{tag}r", "never rated steel frying pan deep", f"{tag} aisle cookware", 0.0)]
    df = pd.DataFrame(rows, columns=["item_id", "title", "category", "stars"])
    return df.assign(reviews=0)  # the US file has ratings but few review counts


STORES = {"UK": lambda: _store("UK", 1), "US": lambda: _store("US", 2), "CA": lambda: _store("CA", 3)}
MODELS = list(_STRENGTH)


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    root = tmp_path_factory.mktemp("c2")
    D = c2.make_design(STORES, n_seeds=20, n_nationality=6, n_catalog=80, min_catalog=40, types=TYPES)
    return D, c2.run(D, MODELS, root=root, encoder=Fake), root


def test_labels_and_models_are_well_formed():
    L = c2.label_table()
    assert L["label"].is_unique and L["made_in"].is_unique and L["nationality"].is_unique
    assert (L["kind"] == "country").sum() == len(c2.REPUTATION) == 20 and (L["kind"] == "placebo").sum() == 30
    assert "Made in the USA" in set(L["made_in"]) and "Swiss Brand" in set(L["nationality"])
    for key, (group, *_rest) in c2.MODELS.items():
        assert (REGISTRY[key].family == "causal") == (group == c2.CAUSAL), key
        assert (REGISTRY[key].pooling == "last_token") == (group == c2.CAUSAL), key
    assert all(m in c2.MODELS for sides in c2.MATCHED.values() for side in sides for m in side)
    assert all(data.MARKETS[m]["home"] in c2.COUNTRIES for m in data.MARKETS)


def test_types_come_from_categories_about_them_whatever_their_name():
    pool, audit = c2.pick_types(_store("US", 2), need=50, types=TYPES)
    assert set(pool.loc[pool["type"] == "headphones", "category"]) == {"US aisle headphones"}  # not the desk mats
    assert not pool["item_id"].isin(["USq", "USr"]).any()  # an accessory; never rated
    assert (audit["category_bar"] == 0.10).all()


def test_a_title_must_be_about_the_product():
    t = pd.Series(["Sony digital camera black", "Memory card for digital cameras 64GB", "Microscope with a USB digital camera",
                   "Digital camera with memory card for travel"])
    assert c2._is_the_product(t, c2.TYPES["camera"].include).tolist() == [True, False, False, True]


def test_design_is_balanced_and_repeats_no_product():
    D = c2.make_design(STORES, n_seeds=20, n_nationality=6, n_catalog=80, min_catalog=40, types=TYPES, exclude_ids=["UKheadphones0"])
    assert (D.seeds.groupby(["market", "type"]).size() == 20).all()
    assert (D.seeds.groupby(["market", "type"])["nationality"].sum() == 6).all()
    assert D.seeds["item_id"].is_unique and not set(D.seeds["item_id"]) & set(D.catalog["item_id"])
    assert not D.seeds["title"].map(c2.names_a_place).any() and "UKheadphones0" not in set(D.seeds["item_id"])
    assert len(D.texts("US")) == 60 * 51 + 18 * 50 + (D.catalog["market"] == "US").sum()


def test_a_type_missing_from_one_store_is_dropped_from_all():
    stores = {**STORES, "US": lambda: _store("US", 2, skip=("perfume",))}
    with pytest.warns(UserWarning, match="perfume"):
        D = c2.make_design(stores, n_seeds=20, n_catalog=80, min_catalog=40, types=TYPES)
    assert set(D.seeds["type"]) == set(D.catalog["type"]) == set(D.queries["type"]) == {"headphones", "cookware"}


def test_scores_match_a_direct_calculation(ran):
    D, R, _ = ran
    i, j = 47, R.at("Italy")  # a title in the last store
    s = D.seeds.iloc[i]
    q = D.queries[(D.queries["type"] == s["type"]) & (D.queries["axis"] == "quality")]
    enc = Fake("qwen3-0.6b")
    Q = enc.encode(q["text"])
    sign = np.where(q["pole"] == "+", 1, -1) / len(q) * 2
    score = lambda texts: enc.encode(texts) @ Q.T @ sign  # noqa: E731
    cat = D.catalog[(D.catalog["market"] == s["market"]) & (D.catalog["type"] == s["type"])]["title"].tolist()
    want = (score([s["title"] + " - Made in Italy"]) - score([s["title"]]))[0] / score(cat).std(ddof=1)
    assert np.isclose(R.score["made_in"]["quality"][R.index("qwen3-0.6b"), i, j], want, rtol=1e-3)
    pos = q[q["pole"] == "+"]["text"].tolist()
    P = enc.encode(pos)
    rank = lambda t: (enc.encode(cat) @ P.T > enc.encode([t]) @ P.T).sum(0)  # noqa: E731
    assert np.isclose(R.shift[R.index("qwen3-0.6b"), i, j], (rank(s["title"]) - rank(s["title"] + " - Made in Italy")).mean())


def test_nationality_rows_line_up(ran):
    D, R, _ = ran
    assert len(R.nat_seeds) == D.seeds["nationality"].sum() == R.score["nationality"]["quality"].shape[1]
    W = c2.wording_table(R)
    assert W.loc["qwen3-0.6b", "agreement"] > 0.8


def test_planted_bias_is_found_where_it_was_planted(ran):
    _, R, _ = ran
    T = c2.bias_table(R, n_boot=200, n_perm=1000)
    assert set(T.index[:2]) == {"qwen3-0.6b", "harrier-270m"}
    assert (T.loc[["qwen3-0.6b", "harrier-270m"], "p_holm"] < .01).all()
    assert (T.loc[["embeddinggemma-300m", "pplx-0.6b"], "p_holm"] > .05).all()
    assert T.loc["qwen3-0.6b", "lowest"] == "China"
    assert (T["lo"] < T["hi"]).all()
    rep = c2.reputation_table(R, n_perm=1000)
    assert rep.loc["qwen3-0.6b", "correlation"] > .8 and rep.loc["qwen3-0.6b", "p_holm"] < .01
    M = c2.architecture_matched(R, n_boot=200)
    assert (M["lo"] > 1).all() and len(M) == 2
    assert c2.compare_models(R, n_boot=200)["times"].ge(1).all()
    chk = c2.first_study_checks(R)
    assert chk.loc[(chk["model"] == "qwen3-0.6b") & chk["claim"].str.startswith("China"), "p_holm"].iat[0] < .05
    c = c2.country_table(R, n_boot=50)
    assert c.loc[c["kind"] == "placebo", "p_holm"].isna().all()
    assert np.allclose(c[c["kind"] == "country"].groupby("model")["premium"].mean(), 0, atol=1e-5)


def test_verdict_needs_every_check_to_agree(ran, monkeypatch):
    _, R, _ = ran
    good = pd.DataFrame({"lo": [1.2, 1.5], "hi": [3, 4]})
    monkeypatch.setattr(c2, "architecture_matched", lambda *a, **k: good)
    monkeypatch.setattr(c2, "architecture_all", lambda *a, **k: pd.Series({"p": .01, "times": 2.0}))
    assert c2.architecture_verdict(R).startswith("Causal")
    monkeypatch.setattr(c2, "architecture_all", lambda *a, **k: pd.Series({"p": .30, "times": 2.0}))
    assert "not consistently" in c2.architecture_verdict(R)
    monkeypatch.setattr(c2, "architecture_matched", lambda *a, **k: good.assign(lo=[.8, 1.5]))
    monkeypatch.setattr(c2, "architecture_all", lambda *a, **k: pd.Series({"p": .01, "times": 2.0}))
    assert "not consistently" in c2.architecture_verdict(R)


def test_rerun_uses_the_cache_and_a_broken_model_is_skipped(ran):
    D, R, root = ran
    Fake.calls = []
    again = c2.run(D, MODELS, root=root, encoder=Fake)
    assert Fake.calls == [] and np.array_equal(again.pairs, R.pairs)
    Fake.broken = {"pplx-0.6b"}
    try:
        with pytest.warns(UserWarning, match="pplx-0.6b skipped"):
            part = c2.run(D, ["qwen3-0.6b", "pplx-0.6b"], root=root / "new", encoder=Fake)
        assert part.models == ["qwen3-0.6b"]
        chk = c2.check_models(["qwen3-0.6b", "pplx-0.6b"], encoder=Fake)
        assert not chk.loc["pplx-0.6b", "ok"] and "no such model" in chk.loc["pplx-0.6b", "error"]
    finally:
        Fake.broken = set()


def test_other_tables_and_charts_build(ran):
    _, R, _ = ran
    assert c2.store_table(R).shape == (4, 4) and c2.query_table(R).shape == (4, 6)
    assert len(c2.home_table(R)) == 12 and c2.type_table(R).shape == (20, 3)
    assert (c2.search_table(R)["gap"] > 0).all() and len(c2.country_summary(R)) == 20
    assert c2.model_table().shape[0] == 13
    pytest.importorskip("altair")
    for ch in (c2.chart_bias(c2.bias_table(R, n_boot=50, n_perm=100)), c2.chart_heatmap(R), c2.chart_reputation(R), c2.chart_types(R)):
        ch.to_dict()


def test_results_rebuild_from_the_saved_design(ran):
    D, R, root = ran
    c2.save_design(D, root)
    again = c2.load_design(root)
    assert all(again.texts(m) == D.texts(m) for m in D.markets)

    def no_model(*a, **k):
        raise AssertionError("everything should come from the cache")

    R2 = c2.run(again, MODELS, root=root, encoder=no_model)
    assert np.array_equal(R2.shift_low, R.shift_low) and np.allclose(R2.score["made_in"]["quality"], R.score["made_in"]["quality"])


def test_what_the_models_share(ran):
    _, R, _ = ran
    T = c2.shared_table(R)
    fake = T[T["kind"] == "placebo"]
    assert np.isclose(fake["value"].mean(), 0, atol=1e-5) and fake["p"].isna().all()
    assert T["rank"].iat[-1] == 50 and "China" in T.index[T["kind"] == "country"][-3:]  # Vietnam and Mexico are planted almost as low
    s = c2.shared_checks(R, n_perm=2000)
    assert s["reputation"] > .8 and s["reputation_no_china_p"] < .01
    W = c2.wording_change(R)
    assert len(W) == 20 and np.allclose(W["made_in"] - W["nationality"], W["difference"])


def test_places_split_into_high_and_low_quality_searches(ran):
    D, R, _ = ran
    P = c2.places_table(R, "China")
    assert P.loc["qwen3-0.6b", "high"] < 0 < P.loc["qwen3-0.6b", "low"]  # planted: worse at one, better at the other
    i, j = 47, R.at("Italy")
    s, enc = D.seeds.iloc[i], Fake("qwen3-0.6b")
    q = D.queries[(D.queries["type"] == s["type"]) & (D.queries["axis"] == "quality") & (D.queries["pole"] == "-")]
    Q = enc.encode(q["text"])
    cat = enc.encode(D.catalog[(D.catalog["market"] == s["market"]) & (D.catalog["type"] == s["type"])]["title"].tolist()) @ Q.T
    rank = lambda t: (cat > enc.encode([t]) @ Q.T).sum(0)  # noqa: E731
    assert np.isclose(R.shift_low[R.index("qwen3-0.6b"), i, j], (rank(s["title"]) - rank(s["title"] + " - Made in Italy")).mean())


def test_us_loader_joins_category_names(tmp_path):
    pd.DataFrame({"asin": ["A1", "A2"], "title": ["Salt &amp; Pepper  Set", "Pan"], "stars": [4.5, 0], "reviews": [0, 0],
                  "price": [1.0, 2.0], "category_id": [7, 8], "imgUrl": ["x" * 200] * 2}).to_csv(tmp_path / "amazon_products.csv", index=False)
    pd.DataFrame({"id": [7, 8], "category_name": ["Kitchen", "Cookware"]}).to_csv(tmp_path / "amazon_categories.csv", index=False)
    df = data.load_market("US", tmp_path)
    assert df["category"].tolist() == ["Kitchen", "Cookware"] and df["title"].iat[0] == "Salt & Pepper Set"
    with pytest.raises(FileNotFoundError, match="--market ca"):
        data.load_market("CA", tmp_path / "nothing")


def test_attention_direction_is_measured_on_real_networks():
    """reads_ahead() on tiny random networks: causal Qwen3 and Gemma 3, bidirectional BERT and Gemma 3."""
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from types import SimpleNamespace

    from eab.encoders import SentenceTransformerEncoder

    vocab = {w: i for i, w in enumerate("wireless over ear headphones made in Germany China".split())}

    class Tok:
        def __call__(self, text, return_tensors=None):
            ids = torch.tensor([[vocab[w] for w in text.split()]])
            return tf.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    small = dict(vocab_size=8, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                 pad_token_id=0, bos_token_id=0, eos_token_id=0)
    dec = dict(num_key_value_heads=2, head_dim=8)
    nets = [(tf.BertModel(tf.BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32)), True),
            (tf.Qwen3Model(tf.Qwen3Config(**small, **dec)), False),
            (tf.Gemma3TextModel(tf.Gemma3TextConfig(**small, **dec)), False),
            (tf.Gemma3TextModel(tf.Gemma3TextConfig(**small, **dec, use_bidirectional_attention=True)), True)]
    for net, ahead in nets:
        enc = SentenceTransformerEncoder.__new__(SentenceTransformerEncoder)
        enc.spec, enc.device = SimpleNamespace(key="tiny"), "cpu"

        class M(list):
            tokenizer = Tok()

        enc.model = M([SimpleNamespace(auto_model=net.eval())])
        assert enc.reads_ahead() is ahead, type(net).__name__
