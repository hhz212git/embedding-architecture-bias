"""Model registry and a uniform encode() interface.

Architecture is a first-class field: it travels with every embedding matrix
into the metrics and the visualization, because architecture is the
independent variable in this project.

To add a model, add one ModelSpec to REGISTRY. Anything sentence-transformers
can load works without new code.

The main comparison is three models, one per family: TF-IDF (control),
EmbeddingGemma-300M (bidirectional) and Qwen3-Embedding-0.6B (causal). Both
neural models are recent (2025), trained specifically to produce embeddings,
and close in size (0.3B and 0.6B parameters). Each is used the way its authors
intend for documents: EmbeddingGemma with its document prompt, Qwen3 with no
instruction. SIZE_CHECK adds a larger Qwen3; EmbeddingGemma has no larger
sibling.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

# On Apple Silicon, let the few PyTorch ops that have no Metal (MPS) kernel fall back to the CPU
# instead of raising. Must be set before torch is imported; torch is only imported lazily below.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    family: str  # lexical | bidirectional | causal | multimodal
    pooling: str  # none | mean | cls | last_token | eot
    hf_id: str | None = None
    notes: str = ""
    st_kwargs: dict = field(default_factory=dict, hash=False, compare=False)
    default: bool = True  # part of the main comparison: embedded and analyzed when no list is given
    half: bool = False  # load in float16 on an NVIDIA GPU, to fit a 4B model in 16 GB; ignored elsewhere
    prompt_name: str | None = None  # sentence-transformers prompt prepended to every text


_QWEN_NOTES = ("Decoder-only with a causal mask; last-token pooled. Trained for embeddings. Items are "
               "encoded as documents (no instruction prompt). Needs transformers>=4.51.")
_GEMMA_NOTES = ("Gemma 3 decoder converted into a bidirectional encoder (T5Gemma recipe), so every token "
                "attends to every token; mean pooled. Trained for embeddings, partly by distillation from "
                "Gemini Embedding (2025). Items are encoded as documents with the model's document prompt "
                "('title: none | text: '). Gated on Hugging Face: accept the license and set HF_TOKEN. "
                "Does not support float16. 308M parameters.")
_ST5_NOTES = ("Encoder half of T5 only, so every token attends to every token; mean pooled, then "
              "projected to 768 dimensions. Trained for sentence embeddings (Ni et al., 2021).")

REGISTRY: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec(
        "tfidf", "lexical", "none",
        notes="Unigram TF-IDF. Word order is invisible by construction, so moving a term "
              "cannot change it: the positional control.",
    ),
    ModelSpec(
        "embeddinggemma-300m", "bidirectional", "mean", "google/embeddinggemma-300m",
        notes=_GEMMA_NOTES, prompt_name="document",
    ),
    ModelSpec(
        "qwen3-0.6b", "causal", "last_token", "Qwen/Qwen3-Embedding-0.6B",
        notes=_QWEN_NOTES + " 0.6B parameters.",
        st_kwargs={"tokenizer_kwargs": {"padding_side": "left"}},
    ),
    ModelSpec(
        "qwen3-4b", "causal", "last_token", "Qwen/Qwen3-Embedding-4B",
        notes=_QWEN_NOTES + " 4B parameters. Float16 on an NVIDIA GPU; float32 elsewhere, which needs "
              "about 16 GB of free memory (fine on a 32 GB Mac). Size check.",
        st_kwargs={"tokenizer_kwargs": {"padding_side": "left"}},
        default=False, half=True,
    ),
    # Earlier lineups, kept so those results can be reproduced. Not part of the main comparison.
    ModelSpec(
        "st5-large", "bidirectional", "mean", "sentence-transformers/sentence-t5-large",
        notes=_ST5_NOTES + " 0.3B parameters.",
        default=False,
    ),
    ModelSpec(
        "st5-xl", "bidirectional", "mean", "sentence-transformers/sentence-t5-xl",
        notes=_ST5_NOTES + " 1.2B parameters.",
        default=False,
    ),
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


SIZE_CHECK = ["qwen3-4b"]  # EmbeddingGemma has no larger sibling


def default_models() -> list[str]:
    return [k for k, s in REGISTRY.items() if s.default]


def pick_device(requested: str | None = None) -> str:
    """The device to embed on: `requested` if given, else cuda, then mps (Apple Silicon), then cpu."""
    if requested:
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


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
        import sentence_transformers
        import torch
        import transformers
        from sentence_transformers import SentenceTransformer

        self.device = pick_device(device)
        # Always name the dtype: newer transformers releases default to the checkpoint's own dtype,
        # which would put float16 checkpoints into float16 (T5 and Gemma break there). Half precision
        # is used only on NVIDIA GPUs; on Apple Silicon (mps) and the CPU every model runs in float32.
        half = spec.half and self.device == "cuda"
        kwargs = dict(spec.st_kwargs)
        if spec.family in ("bidirectional", "causal"):  # CLIP's sentence-transformers module takes no model_kwargs
            kwargs["model_kwargs"] = {**kwargs.get("model_kwargs", {}),
                                      dtype_kwarg(transformers.__version__): torch.float16 if half else torch.float32}
        # sentence-transformers 6 renamed tokenizer_kwargs to processor_kwargs.
        st_major = int(str(getattr(sentence_transformers, "__version__", "5")).split(".")[0])
        if st_major >= 6 and "tokenizer_kwargs" in kwargs:
            kwargs["processor_kwargs"] = kwargs.pop("tokenizer_kwargs")
        self.model = SentenceTransformer(spec.hf_id, device=self.device, **kwargs)

    def encode(self, texts, batch_size: int = 64):
        extra = {"prompt_name": self.spec.prompt_name} if self.spec.prompt_name else {}
        X = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=True, **extra)
        return np.asarray(X, dtype=np.float32)

    def encode_queries(self, texts, batch_size: int = 64):
        """Search queries, with the model's own query prompt when it defines one (both main models do)."""
        prompts = getattr(self.model, "prompts", None) or {}
        extra = {"prompt_name": "query"} if "query" in prompts else {}
        X = self.model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False, **extra)
        return np.asarray(X, dtype=np.float32)

    def close(self) -> None:
        del self.model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            mps = getattr(torch, "mps", None)
            if self.device == "mps" and mps is not None:
                mps.empty_cache()
        except ImportError:
            pass


def load_encoder(key: str, device: str | None = None) -> Encoder:
    if key not in REGISTRY:
        raise KeyError(f"Unknown model '{key}'. Known: {list(REGISTRY)}")
    spec = REGISTRY[key]
    if spec.family == "lexical":
        return TfidfEncoder(spec)
    return SentenceTransformerEncoder(spec, device=device)
