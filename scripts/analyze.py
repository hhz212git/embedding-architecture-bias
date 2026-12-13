"""Stage 3 (CPU): metrics, aligned 2D layouts, and the viz bundle in viz/data/."""

import argparse

import pandas as pd

from eab import paths, pipeline
from eab.encoders import REGISTRY, default_models


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", action="append", choices=list(REGISTRY),
                    help=f"repeatable; default: {default_models()}")
    ap.add_argument("--k", type=int, default=10, help="neighbors per item")
    ap.add_argument("--projection", choices=["umap", "pca"], default="umap")
    ap.add_argument("--reference", help="model whose layout the others are aligned to "
                                        "(default: the first bidirectional model)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    paths.load_env()
    table = pipeline.analyze(k=a.k, projection=a.projection, reference=a.reference, seed=a.seed,
                             models=a.model)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(table[["model", "family", "neighbor_purity", "anisotropy", "gender_shift_front",
                     "gender_shift_end", "position_dependence", "position_shift"]].round(4))


if __name__ == "__main__":
    main()
