"""The three pipeline stages. scripts/*.py are thin command-line wrappers.

  build_sample  full catalog -> sample.csv, pairs.csv, perturbations.csv   (CPU)
  embed         sample + perturbations -> one matrix pair per model        (GPU, Apple Silicon or CPU)
  analyze       matrices -> metrics, aligned 2D layouts, viz bundle         (CPU)

Stages communicate only through files under the data root, so each can be
rerun on its own and an interrupted run never costs more than one model.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from . import paths
from .data import load_amazon_uk, read_table
from .encoders import REGISTRY, default_models, load_encoder
from .export import export_bundle
from .io import load_matrix, matrix_exists, save_matrix
from .metrics import gender_effects, neighbor_table, summarize
from .project import align_to, reduce_2d
from .sampling import (add_pair_items, build_perturbations, choose_categories, clean_titles,
                       find_gendered_pairs, stratified_sample, tag_gender)


def build_sample(raw: str | Path | pd.DataFrame, categories: list[str] | None = None,
                 n_categories: int = 20, n_per_category: int = 300, seed: int = 0,
                 pair_threshold: float = 0.6, max_pairs_per_group: int = 50,
                 pair_group_by: str | None = "category", out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else paths.interim_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    full = raw if isinstance(raw, pd.DataFrame) else load_amazon_uk(raw)
    full = clean_titles(full)

    cats = categories or choose_categories(full, n_categories, n_per_category, seed)
    unknown = sorted(set(cats) - set(full["category"]))
    if unknown:
        raise ValueError(f"Categories not in the data: {unknown}")
    pool = tag_gender(full[full["category"].isin(cats)])

    sample = stratified_sample(pool, cats, n_per_category, seed)
    pairs = find_gendered_pairs(pool, min_similarity=pair_threshold,
                                max_per_group=max_pairs_per_group, group_by=pair_group_by, seed=seed)
    sample = add_pair_items(sample, pool, pairs).drop_duplicates("item_id").reset_index(drop=True)
    perturb = build_perturbations(sample)

    sample.to_csv(out_dir / "sample.csv", index=False)
    pairs.to_csv(out_dir / "pairs.csv", index=False)
    perturb.to_csv(out_dir / "perturbations.csv", index=False)

    stats = {
        "categories": cats,
        "n_items": int(len(sample)),
        "n_pairs": int(len(pairs)),
        "n_perturbed_items": int(perturb["item_id"].nunique()) if len(perturb) else 0,
        "gender_markers": sample["gender_marker"].value_counts().to_dict(),
    }
    (out_dir / "sample_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def _versions() -> dict:
    out = {}
    for mod in ("torch", "transformers", "sentence_transformers", "sklearn"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return out


def _all_finite(M) -> bool:
    import numpy as np
    from scipy import sparse

    return bool(np.isfinite(M.data if sparse.issparse(M) else M).all())


def embed(models: list[str] | None = None, batch_size: int = 64, force: bool = False,
          device: str | None = None, in_dir: Path | None = None, out_dir: Path | None = None) -> list[str]:
    in_dir = Path(in_dir) if in_dir else paths.interim_dir()
    out_dir = Path(out_dir) if out_dir else paths.embeddings_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = read_table(in_dir / "sample.csv")
    perturb = read_table(in_dir / "perturbations.csv")
    done = []
    for key in models or default_models():
        stem = out_dir / key
        if matrix_exists(stem) and not force:
            print(f"[{key}] cached, skipping (use --force to recompute)")
            continue
        t0 = time.time()
        enc = load_encoder(key, device=device)
        used = getattr(enc, "device", "cpu")
        print(f"[{key}] embedding on {used}")
        enc.fit(sample["title"])
        X = enc.encode(sample["title"], batch_size=batch_size)
        P = enc.encode(perturb["text"], batch_size=batch_size) if len(perturb) else None
        enc.close()
        for name, M in (("titles", X), ("perturbations", P)):
            if M is not None and not _all_finite(M):
                raise ValueError(f"[{key}] non-finite values in the {name} embeddings (float16 overflow?). "
                                 "Nothing was saved; set half=False for this model and rerun.")
        save_matrix(stem, X)
        if P is not None:
            save_matrix(out_dir / f"{key}__perturb", P)
        meta = {**asdict(REGISTRY[key]), "n_items": int(X.shape[0]), "dim": int(X.shape[1]),
                "n_perturbations": int(len(perturb)), "device": used, "seconds": round(time.time() - t0, 1),
                "versions": _versions()}
        (out_dir / f"{key}__meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(f"[{key}] {X.shape[0]} x {X.shape[1]} in {meta['seconds']}s")
        done.append(key)
    return done


def analyze(k: int = 10, projection: str = "umap", reference: str | None = None, seed: int = 0,
            models: list[str] | None = None, in_dir: Path | None = None, emb_dir: Path | None = None,
            out_dir: Path | None = None) -> pd.DataFrame:
    """Metrics and layouts for `models` (default: the main comparison), in registry order.

    Matrices on disk for other models (an earlier lineup, say) are left out. Layouts are aligned
    to `reference`, by default the first bidirectional model.
    """
    in_dir = Path(in_dir) if in_dir else paths.interim_dir()
    emb_dir = Path(emb_dir) if emb_dir else paths.embeddings_dir()
    out_dir = Path(out_dir) if out_dir else paths.viz_data_dir()
    sample = read_table(in_dir / "sample.csv")
    perturb = read_table(in_dir / "perturbations.csv")
    wanted = models or default_models()
    unknown = [m for m in wanted if m not in REGISTRY]
    if unknown:
        raise KeyError(f"Unknown model(s) {unknown}. Known: {list(REGISTRY)}")
    keys = [key for key in REGISTRY if key in wanted and matrix_exists(emb_dir / key)]
    missing = [m for m in wanted if m not in keys]
    if missing:
        print(f"No embeddings yet for {missing}; run the embed stage for them. Analyzing {keys}.")
    if not keys:
        raise FileNotFoundError(f"No embeddings in {emb_dir} for {wanted}. Run the embed stage first.")
    if reference is None:
        reference = next((key for key in keys if REGISTRY[key].family == "bidirectional"), keys[0])

    item_ids, labels = sample["item_id"].tolist(), sample["category"].to_numpy()
    summaries, coords, neighbors, effects = {}, {}, {}, {}
    for key in keys:
        X = load_matrix(emb_dir / key)
        if X.shape[0] != len(sample):
            raise ValueError(f"[{key}] has {X.shape[0]} rows but sample has {len(sample)}; re-run embed --force")
        P = load_matrix(emb_dir / f"{key}__perturb") if matrix_exists(emb_dir / f"{key}__perturb") else None
        neighbors[key] = neighbor_table(X, k)
        effects[key] = gender_effects(perturb, P, item_ids, X)
        summaries[key] = summarize(X, labels, neighbors[key], effects[key])
        coords[key] = reduce_2d(X, method=projection, seed=seed)
        print(f"[{key}] purity={summaries[key]['neighbor_purity']:.3f} "
              f"anisotropy={summaries[key]['anisotropy']:.3f}")

    ref = reference if reference in coords else keys[0]
    for key in keys:
        if key != ref:
            coords[key] = align_to(coords[ref], coords[key])

    export_bundle(out_dir, sample, REGISTRY, summaries, coords, neighbors, effects)
    # A second copy next to the data, so a fresh runtime can explore without re-running this stage.
    export_bundle(in_dir / "viz", sample, REGISTRY, summaries, coords, neighbors, effects)
    table = pd.DataFrame([{"model": key, "family": REGISTRY[key].family,
                           "pooling": REGISTRY[key].pooling, **summaries[key]} for key in keys])
    table.to_csv(in_dir / "summary.csv", index=False)
    return table
