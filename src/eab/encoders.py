"""Model registry and a uniform encode() interface.

Architecture is a first-class field: it travels with every embedding matrix
into the metrics and the visualization, because architecture is the
independent variable in this project.

To add a model, add one ModelSpec to REGISTRY. Anything sentence-transformers
can load works without new code.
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
    default: bool = True  # included when running "all"


REGISTRY: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec(
        "tfidf", "lexical", "none",
        notes="Unigram TF-IDF. Word order is invisible by construction, so moving a term "
              "cannot change it: the positional control.",
    ),
    ModelSpec(
        "mpnet", "bidirectional", "mean", "sentence-transformers/all-mpnet-base-v2",
        notes="MPNet encoder; every token attends to every token; mean pooled.",
    ),
    ModelSpec(
        "bge-base", "bidirectional", "cls", "BAAI/bge-base-en-v1.5",
        notes="BERT encoder trained contrastively; CLS pooled. A second bidirectional model "
              "separates architecture effects from one model's quirks.",
    ),
    ModelSpec(
        "qwen3-0.6b", "causal", "last_token", "Qwen/Qwen3-Embedding-0.6B",
        notes="Decoder-only with a causal mask; last-token pooled. Items are encoded as "
              "documents (no instruction prompt). Needs transformers>=4.51.",
        st_kwargs={"tokenizer_kwargs": {"padding_side": "left"}},
    ),
    ModelSpec(
        "clip-b32", "multimodal", "eot", "sentence-transformers/clip-ViT-B-32",
        notes="CLIP text tower (causal mask, end-of-text pooling); 77-token limit. "
              "Stretch goal for the image arm.",
        default=False,
    ),
]}


def default_models() -> list[str]:
    return [k for k, s in REGISTRY.items() if s.default]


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

        self.model = SentenceTransformer(spec.hf_id, device=device, **spec.st_kwargs)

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
