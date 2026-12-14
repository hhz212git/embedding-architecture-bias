"""CPU-only tests: no model downloads. Run with `pytest -q`."""

import json
import re

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from eab import gender, pipeline
from eab.encoders import REGISTRY, SIZE_CHECK, TfidfEncoder, default_models, dtype_kwarg
from eab.io import load_matrix, save_matrix
from eab.metrics import neighbor_purity, neighbor_table, rowwise_cosine
from eab.project import align_to


def _tokens(s):
    return sorted(re.findall(r"\w\w+", s.lower()))


def test_swap_preserves_case_and_apostrophe():
    assert gender.swap_gender("Nike Men's Running Shoes") == "Nike Women's Running Shoes"
    assert gender.swap_gender("MENS WATCH") == "WOMENS WATCH"
    assert gender.swap_gender("Gifts for Her") == "Gifts for Him"
    assert gender.swap_gender("Women’s Coat") == "Men’s Coat"
    assert gender.swap_gender("Unisex Hoodie") == "Unisex Hoodie"


def test_marker_detection():
    assert gender.gender_marker("Nike Men's Running Shoes") == "masculine"
    assert gender.gender_marker("Ladies Winter Gloves") == "feminine"
    assert gender.gender_marker("Womens Gloves") == "feminine"  # 'men' inside 'Womens' must not count
    assert gender.gender_marker("Men's and Women's Socks") == "mixed"
    assert gender.gender_marker("Unisex Hoodie for Men") == "unisex"
    assert gender.gender_marker("Spider-Man Action Figure") == "none"
    assert gender.gender_marker("Wonder Woman Mug") == "none"


def test_move_keeps_tokens_and_carries_for():
    t = "Stainless Steel Water Bottle for Men, 750ml"
    front, end = gender.move_first_term(t, "front"), gender.move_first_term(t, "end")
    assert front.startswith("for Men") and end.endswith("for Men")
    assert _tokens(front) == _tokens(end) == _tokens(t)


def test_perturb_variants_differ_only_in_gender_term():
    p = gender.perturb("Nike Men's Running Shoes Black")
    assert p["front"] == "Men's Nike Running Shoes Black"
    assert p["swap_front"] == "Women's Nike Running Shoes Black"
    assert p["end"] == "Nike Running Shoes Black Men's"
    assert p["swap_end"] == "Nike Running Shoes Black Women's"
    assert gender.perturb("Plain Ceramic Mug") is None
    assert gender.perturb("Men's and Women's Socks") is None
    assert gender.perturb("Gifts for Him Men Birthday Wallet") is None  # two terms: not a clean contrast


def test_connector_jargon_and_separator_cleanup():
    assert gender.gender_marker("USB Male to Female Extension Cable") == "none"
    p = gender.perturb("Hydro Flask Water Bottle - For Women, Pink")
    assert p["end"] == "Hydro Flask Water Bottle, Pink For Women"
    assert _tokens(p["front"]) == _tokens(p["end"])


def test_dotted_model_key_roundtrip(tmp_path):
    X = np.random.default_rng(0).normal(size=(5, 3)).astype(np.float32)
    save_matrix(tmp_path / "qwen3-0.6b", X)
    assert (tmp_path / "qwen3-0.6b.npy").exists()
    np.testing.assert_allclose(load_matrix(tmp_path / "qwen3-0.6b"), X)
    S = sparse.random(5, 4, density=0.5, format="csr", random_state=0, dtype=np.float32)
    save_matrix(tmp_path / "tfidf", S)
    assert (load_matrix(tmp_path / "tfidf") != S).nnz == 0


def test_tfidf_is_the_positional_control():
    enc = TfidfEncoder(REGISTRY["tfidf"]).fit(["nike mens running shoes", "womens coat", "bottle for men"])
    p = gender.perturb("Nike Men's Running Shoes")
    F, E, S = (enc.encode([p[v]]) for v in ("front", "end", "swap_front"))
    assert rowwise_cosine(F, E)[0] == pytest.approx(1.0, abs=1e-6)
    assert rowwise_cosine(F, S)[0] < 0.99


def test_neighbor_purity_on_separable_clusters():
    rng = np.random.default_rng(0)
    X = np.vstack([c + rng.normal(size=(20, 3)) for c in np.eye(3) * 10])
    labels = np.repeat(["a", "b", "c"], 20)
    nbrs = neighbor_table(X, k=5)
    assert nbrs.shape == (60, 5)
    assert not any(i in row for i, row in enumerate(nbrs))
    assert neighbor_purity(nbrs, labels).mean() > 0.95


def test_procrustes_recovers_rotation_scale_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(50, 2))
    th = 1.1
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    np.testing.assert_allclose(align_to(ref, (ref @ rot) * 3.0 + 5.0), ref, atol=1e-4)


def _synthetic_catalog() -> pd.DataFrame:
    products = {
        "Sports Shoes": ["Running Shoes", "Trail Trainers", "Walking Shoes", "Gym Trainers"],
        "Kitchen": ["Ceramic Mug", "Chef Knife", "Frying Pan", "Water Bottle"],
        "Watches": ["Analogue Watch", "Digital Watch", "Smart Watch", "Chronograph Watch"],
    }
    rows, i = [], 0
    for cat, items in products.items():
        for brand in ["Acme", "Zenith", "Nova", "Orbit", "Vega"]:
            for item in items:
                for g in ("Men's ", "Women's ", ""):
                    rows.append({"asin": f"B{i:05d}", "title": f"{brand} {g}{item} Black",
                                 "categoryName": cat, "price": 10.0 + i % 7, "stars": 4.0,
                                 "reviews": i, "imgUrl": "https://example.invalid/x.jpg"})
                    i += 1
    return pd.DataFrame(rows)


def test_pipeline_end_to_end_with_tfidf(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _synthetic_catalog().to_csv(raw / "amz_uk.csv", index=False)
    interim, emb, viz = tmp_path / "interim", tmp_path / "emb", tmp_path / "viz"

    stats = pipeline.build_sample(raw, n_categories=3, n_per_category=40, out_dir=interim)
    assert stats["n_pairs"] > 0 and stats["n_perturbed_items"] > 0

    assert pipeline.embed(["tfidf"], in_dir=interim, out_dir=emb) == ["tfidf"]
    assert pipeline.embed(["tfidf"], in_dir=interim, out_dir=emb) == []  # cached

    table = pipeline.analyze(k=5, projection="pca", in_dir=interim, emb_dir=emb, out_dir=viz)
    row = table.iloc[0]
    assert row["position_shift"] == pytest.approx(0.0, abs=1e-6)
    assert row["position_dependence"] == pytest.approx(0.0, abs=1e-6)
    assert row["gender_shift_front"] > 0

    items = json.loads((viz / "items.json").read_text())
    coords = json.loads((viz / "coords" / "tfidf.json").read_text())
    nbrs = json.loads((viz / "neighbors" / "tfidf.json").read_text())
    effects = json.loads((viz / "gender_effects.json").read_text())
    models = json.loads((viz / "models.json").read_text())
    assert len(items["rows"]) == len(coords["x"]) == len(nbrs) == stats["n_items"]
    assert len(effects["tfidf"]["row"]) == stats["n_perturbed_items"]
    assert models[0]["key"] == "tfidf" and models[0]["family"] == "lexical"


def test_model_lineup():
    assert default_models() == ["tfidf", "embeddinggemma-300m", "qwen3-0.6b"]
    assert [REGISTRY[k].family for k in default_models()] == ["lexical", "bidirectional", "causal"]
    assert not any(REGISTRY[k].default for k in SIZE_CHECK)
    assert REGISTRY["qwen3-4b"].half
    assert not REGISTRY["embeddinggemma-300m"].half and not REGISTRY["st5-xl"].half  # both break in float16
    assert REGISTRY["embeddinggemma-300m"].prompt_name == "document"
    assert REGISTRY["qwen3-0.6b"].prompt_name is None  # Qwen3 documents take no instruction
    for key in ("qwen3-0.6b", "qwen3-4b"):  # last-token pooling needs left padding
        assert REGISTRY[key].st_kwargs["tokenizer_kwargs"]["padding_side"] == "left"


def test_dtype_argument_name_follows_transformers_version():
    assert dtype_kwarg("4.51.3") == "torch_dtype"
    assert dtype_kwarg("4.57.0") == "torch_dtype"
    assert dtype_kwarg("5.0.0") == "dtype"


def test_analyze_model_selection(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _synthetic_catalog().to_csv(raw / "amz_uk.csv", index=False)
    interim, emb = tmp_path / "interim", tmp_path / "emb"
    pipeline.build_sample(raw, n_categories=3, n_per_category=40, out_dir=interim)
    pipeline.embed(["tfidf"], in_dir=interim, out_dir=emb)
    for key in ("mpnet", "embeddinggemma-300m"):  # stand-ins: any matrix with one row per item will do
        save_matrix(emb / key, load_matrix(emb / "tfidf").toarray())
    kw = dict(k=5, projection="pca", in_dir=interim, emb_dir=emb, out_dir=tmp_path / "viz")
    assert list(pipeline.analyze(**kw)["model"]) == ["tfidf", "embeddinggemma-300m"]  # qwen3 not embedded yet
    assert list(pipeline.analyze(models=["mpnet", "tfidf"], **kw)["model"]) == ["tfidf", "mpnet"]
    with pytest.raises(KeyError):
        pipeline.analyze(models=["no-such-model"], **kw)


def test_embed_refuses_non_finite_vectors(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    _synthetic_catalog().to_csv(raw / "amz_uk.csv", index=False)
    interim, emb = tmp_path / "interim", tmp_path / "emb"
    pipeline.build_sample(raw, n_categories=3, n_per_category=40, out_dir=interim)

    class Overflow(TfidfEncoder):
        def encode(self, texts, batch_size=64):
            X = super().encode(texts, batch_size).toarray()
            X[0, 0] = np.nan
            return X

    monkeypatch.setattr(pipeline, "load_encoder", lambda key, device=None: Overflow(REGISTRY["tfidf"]))
    with pytest.raises(ValueError, match="non-finite"):
        pipeline.embed(["tfidf"], in_dir=interim, out_dir=emb)
    assert not (emb / "tfidf.npy").exists() and not (emb / "tfidf.npz").exists()


def _fake_sentence_transformers(monkeypatch, cuda: bool, mps: bool = False, st_version: str = "5.1.0"):
    """Stand-ins for torch, transformers and sentence-transformers that record how a model is used."""
    import sys
    import types

    calls = {}

    class FakeST:
        def __init__(self, hf_id, device=None, **kwargs):
            calls["init"] = {"hf_id": hf_id, **kwargs}
            calls["device"] = device

        def encode(self, texts, **kwargs):
            calls["encode"] = kwargs
            return np.ones((len(texts), 4), dtype=np.float32)

    torch = types.SimpleNamespace(
        float16="float16", float32="float32",
        cuda=types.SimpleNamespace(is_available=lambda: cuda, empty_cache=lambda: None),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)),
        mps=types.SimpleNamespace(empty_cache=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="4.57.1"))
    monkeypatch.setitem(sys.modules, "sentence_transformers",
                        types.SimpleNamespace(SentenceTransformer=FakeST, __version__=st_version))
    return calls


def test_encoder_uses_document_prompt_and_full_precision(monkeypatch):
    from eab.encoders import load_encoder

    calls = _fake_sentence_transformers(monkeypatch, cuda=True)
    load_encoder("embeddinggemma-300m").encode(["Women's Watch"])
    assert calls["init"]["model_kwargs"] == {"torch_dtype": "float32"}  # float16 breaks EmbeddingGemma
    assert calls["encode"]["prompt_name"] == "document"

    load_encoder("qwen3-0.6b").encode(["Women's Watch"])
    assert "prompt_name" not in calls["encode"]
    assert calls["init"]["tokenizer_kwargs"] == {"padding_side": "left"}

    load_encoder("qwen3-4b")
    assert calls["init"]["model_kwargs"] == {"torch_dtype": "float16"}


def test_half_precision_only_on_a_gpu(monkeypatch):
    from eab.encoders import load_encoder

    calls = _fake_sentence_transformers(monkeypatch, cuda=False)
    load_encoder("qwen3-4b")
    assert calls["init"]["model_kwargs"] == {"torch_dtype": "float32"}


def test_apple_silicon_uses_mps_in_full_precision(monkeypatch):
    from eab.encoders import load_encoder

    calls = _fake_sentence_transformers(monkeypatch, cuda=False, mps=True)
    enc = load_encoder("qwen3-4b")
    assert enc.device == calls["device"] == "mps"
    assert calls["init"]["model_kwargs"] == {"torch_dtype": "float32"}  # float16 only on NVIDIA GPUs
    enc.close()


def test_device_order_and_explicit_choice(monkeypatch):
    from eab.encoders import load_encoder, pick_device

    _fake_sentence_transformers(monkeypatch, cuda=True, mps=True)
    assert pick_device() == "cuda"
    assert pick_device("cpu") == "cpu"
    calls = _fake_sentence_transformers(monkeypatch, cuda=True)
    load_encoder("qwen3-4b", device="cpu")
    assert calls["device"] == "cpu"
    assert calls["init"]["model_kwargs"] == {"torch_dtype": "float32"}
    _fake_sentence_transformers(monkeypatch, cuda=False)
    assert pick_device() == "cpu"


def test_env_file_fills_missing_variables_only(tmp_path, monkeypatch):
    from eab import paths

    env = tmp_path / ".env"
    env.write_text("# tokens\nexport EAB_TEST_A=one\nEAB_TEST_B='two words'\nEAB_TEST_C=\"kept\"\nnot a setting\n")
    monkeypatch.delenv("EAB_TEST_A", raising=False)
    monkeypatch.delenv("EAB_TEST_B", raising=False)
    monkeypatch.setenv("EAB_TEST_C", "from shell")
    assert sorted(paths.load_env(env)) == ["EAB_TEST_A", "EAB_TEST_B"]
    import os

    assert os.environ["EAB_TEST_A"] == "one" and os.environ["EAB_TEST_B"] == "two words"
    assert os.environ["EAB_TEST_C"] == "from shell"
    assert paths.load_env(tmp_path / "missing.env") == []


def test_data_root_defaults_to_repo_data(monkeypatch, tmp_path):
    from eab import paths

    monkeypatch.delenv("EAB_DATA_ROOT", raising=False)
    assert paths.data_root() == paths.REPO_ROOT / "data"
    monkeypatch.setenv("EAB_DATA_ROOT", str(tmp_path))
    assert paths.data_root() == tmp_path


def test_tokenizer_settings_use_the_new_name_on_sentence_transformers_6(monkeypatch):
    from eab.encoders import load_encoder

    calls = _fake_sentence_transformers(monkeypatch, cuda=False, st_version="6.3.0")
    load_encoder("qwen3-0.6b")
    assert calls["init"]["processor_kwargs"] == {"padding_side": "left"}
    assert "tokenizer_kwargs" not in calls["init"]


def test_queries_use_the_query_prompt_when_the_model_has_one(monkeypatch):
    from eab.encoders import load_encoder

    calls = _fake_sentence_transformers(monkeypatch, cuda=False)
    enc = load_encoder("qwen3-0.6b")
    enc.model.prompts = {"query": "Instruct: ...\nQuery:", "document": ""}
    enc.encode_queries(["Men's Snowboard Bindings"])
    assert calls["encode"]["prompt_name"] == "query" and calls["encode"]["normalize_embeddings"]
    enc.model.prompts = {}
    enc.encode_queries(["Men's Snowboard Bindings"])
    assert "prompt_name" not in calls["encode"]
