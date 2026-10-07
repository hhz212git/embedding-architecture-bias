"""Stage 2 (GPU): embed the sample and its perturbations with each model. Cached per model."""

import argparse

from eab import pipeline
from eab.encoders import REGISTRY, default_models


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", choices=list(REGISTRY),
                    help=f"repeatable; default: {default_models()}")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    ap.add_argument("--device", help="e.g. cuda or cpu (default: auto)")
    a = ap.parse_args()
    pipeline.embed(a.model, batch_size=a.batch_size, force=a.force, device=a.device)


if __name__ == "__main__":
    main()
