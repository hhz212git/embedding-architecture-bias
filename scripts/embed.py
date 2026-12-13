"""Stage 2: embed the sample and its perturbations with each model. Cached per model.

Runs on an NVIDIA GPU, Apple Silicon (mps) or the CPU, whichever is available.
"""

import argparse

from eab import paths, pipeline
from eab.encoders import REGISTRY, default_models


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", choices=list(REGISTRY),
                    help=f"repeatable; default: {default_models()}")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    ap.add_argument("--device", help="cuda, mps or cpu (default: the first one available, in that order)")
    a = ap.parse_args()
    paths.load_env()  # HF_TOKEN for gated models such as EmbeddingGemma
    pipeline.embed(a.model, batch_size=a.batch_size, force=a.force, device=a.device)


if __name__ == "__main__":
    main()
