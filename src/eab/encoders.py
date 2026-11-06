"""Model registry and a uniform encode() interface.

Architecture is a first-class field: it travels with every embedding matrix
into the metrics and the visualization, because architecture is the
independent variable in this project.

To add a model, add one ModelSpec to REGISTRY. Anything sentence-transformers
can load works without new code.

The main comparison is three models, one per family: TF-IDF (control),
Sentence-T5-large (bidirectional) and Qwen3-Embedding-0.6B (causal). Both
neural models were trained specifically to produce sentence embeddings, and
they are close in size (0.3B and 0.6B parameters). SIZE_CHECK adds one larger
model per family, so a difference that holds at both sizes can be attributed
to architecture rather than scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ModelSpec:
    key: str
    family: str  # lexical | bidirectional | causal | multimodal
    pooling: str  # none | mean | cls | last_token | eot
    hf_id: str | None = None
    notes: str = ""
    st_kwargs: dict = field(default_factory=dict, hash=False, compare=False)
    default: bool = True  # part of the main comparison: embedded and analyzed when no list is given
    half: bool = False  # load in float16 on a GPU; needed to fit a 4B model on a free Colab T4


_QWEN_NOTES = ("Decoder-only with a causal mask; last-token pooled. Trained for embeddings. Items are "
               "encoded as documents (no instruction prompt). Needs transformers>=4.51.")
_ST5_NOTES = ("Encoder half of T5 only, so every token attends to every token; mean pooled, then "
              "projected to 768 dimensions. Trained for sentence embeddings (Ni et al., 2021).")

REGISTRY: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec(
        "tfidf", "lexical", "none",
        notes="Unigram TF-IDF. Word order is invisible by construction, so moving a term "
              "cannot change it: the positional control.",
    ),
    ModelSpec(
        "st5-large", "bidirectional", "mean", "sentence-transformers/sentence-t5-large",
        notes=_ST5_NOTES + " 0.3B parameters.",
    ),
    ModelSpec(
        "st5-xl", "bidirectional", "mean", "sentence-transformers/sentence-t5-xl",
        notes=_ST5_NOTES + " 1.2B parameters. Size check.",
        default=False,
    ),
    ModelSpec(
        "qwen3-0.6b", "causal", "last_token", "Qwen/Qwen3-Embedding-0.6B",
        notes=_QWEN_NOTES + " 0.6B parameters.",
        st_kwargs={"tokenizer_kwargs": {"padding_side": "left"}},
    ),
    ModelSpec(
        "qwen3-4b", "causal", "last_token", "Qwen/Qwen3-Embedding-4B",
        notes=_QWEN_NOTES + " 4B parameters, loaded in float16 to fit a T4. Size check.",
        st_kwargs={"tokenizer_kwargs": {"padding_side": "left"}},
        default=False, half=True,
    ),
    # Earlier lineup, kept so those results can be reproduced. Not part of the main comparison.
    ModelSpec(
        "mpnet", "bidirectional", "mean", "sentence-transformers/all-mpnet-base-v2",
        notes="MPNet encoder; every token attends to every token; mean pooled.",
        default=False,
    ),
    ModelSpec(
        "bge-base", "bidirectional", "cls", "BAAI/bge-base-en-v1.5",
        notes="BERT encoder trained contrastively; CLS pooled.",
        default=False,
    ),
    ModelSpec(
        "clip-b32", "multimodal", "eot", "sentence-transformers/clip-ViT-B-32",
        notes="CLIP text tower (causal mask, end-of-text pooling); 77-token limit. "
              "Stretch goal for the image arm.",
        default=False,
    ),
]}


SIZE_CHECK = ["st5-xl", "qwen3-4b"]


def default_models() -> list[str]:
    return [k for k, s in REGISTRY.items() if s.default]


def dtype_kwarg(transformers_version: str) -> str:
    """Name of the from_pretrained dtype argument: 'torch_dtype' until transformers 5, 'dtype' after."""
    return "dtype" if int(transformers_version.split(".")[0]) >= 5 else "torch_dtype"


class Encoder:
    def __init__(self, spec: ModelSpec):
        self.spec = spec

    def fit(self, texts: Iterable[str]) -> "Encoder":
        return self

    def encode(self, texts: Iterable[str], batch_size: int = 64):
        raise NotImplementedError

    def close(self) -> None:
        pass


class TfidfEncoder(Encoder):
    def __init__(self, spec: ModelSpec, max_features: int = 50_000):
        super().__init__(spec)
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Unigrams only: n-grams would make word order partly visible and break the control.
        self.vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, dtype=np.float32)
        self._fitted = False

    def fit(self, texts):
        self.vec.fit(list(texts))
        self._fitted = True
        return self

    def encode(self, texts, batch_size: int = 64):
        if not self._fitted:
            raise RuntimeError("TfidfEncoder: call fit() on the base corpus before encode().")
        return self.vec.transform(list(texts))  # sparse CSR, rows L2-normalized


class SentenceTransformerEncoder(Encoder):
    def __init__(self, spec: ModelSpec, device: str | None = None):
        super().__init__(spec)
        from sentence_transformers import SentenceTransformer

        kwargs = dict(spec.st_kwargs)
        if spec.half:
            import torch
            import transformers

            if torch.cuda.is_available() and device != "cpu":
                # Load straight into float16: a 4B model in float32 does not fit in free-Colab RAM.
                kwargs["model_kwargs"] = {**kwargs.get("model_kwargs", {}),
                                          dtype_kwarg(transformers.__version__): torch.float16}
        self.model = SentenceTransformer(spec.hf_id, device=device, **kwargs)

    def encode(self, texts, batch_size: int = 64):
        X = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=True)
        return np.asarray(X, dtype=np.float32)

    def close(self) -> None:
        del self.model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def load_encoder(key: str, device: str | None = None) -> Encoder:
    if key not in REGISTRY:
        raise KeyError(f"Unknown model '{key}'. Known: {list(REGISTRY)}")
    spec = REGISTRY[key]
    if spec.family == "lexical":
        return TfidfEncoder(spec)
    return SentenceTransformerEncoder(spec, device=device)
