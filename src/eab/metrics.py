"""Metrics that compare how each model organizes the same items.

All similarities are cosine. Every function accepts dense arrays or sparse
matrices (TF-IDF).

  neighbor purity      share of an item's k nearest neighbors in its own category
  anisotropy           mean cosine between random pairs; high means the space is
                       crowded into a narrow cone (common for decoder embeddings)
  gender shift         1 - cos(text, same text with the gendered term swapped),
                       measured with the term moved to the front and to the end
  position dependence  gender shift at end minus at front. The causal + last-token
                       hypothesis predicts > 0; bidirectional models should sit near 0
  position shift       1 - cos(term at front, term at end). TF-IDF is exactly 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def rowwise_cosine(A, B) -> np.ndarray:
    A, B = normalize(A), normalize(B)
    if sparse.issparse(A):
        return np.asarray(A.multiply(B).sum(axis=1)).ravel()
    return np.einsum("ij,ij->i", A, B)


def neighbor_table(X, k: int = 10) -> np.ndarray:
    """(n, k) indices of each row's k nearest neighbors, excluding itself."""
    n = X.shape[0]
    k = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(X)
    _, idx = nn.kneighbors(X)
    out = np.empty((n, k), dtype=np.int32)
    for i in range(n):
        out[i] = idx[i][idx[i] != i][:k]
    return out


def neighbor_purity(nbrs: np.ndarray, labels) -> np.ndarray:
    labels = np.asarray(labels)
    return (labels[nbrs] == labels[:, None]).mean(axis=1)


def neighbor_overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-item Jaccard overlap of two models' neighbor sets."""
    return np.array([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)])


def anisotropy(X, n_pairs: int = 20_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    i, j = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    keep = i != j
    return float(rowwise_cosine(X[i[keep]], X[j[keep]]).mean())


def gender_effects(perturb: pd.DataFrame, P, item_ids, X) -> pd.DataFrame:
    """Per-item similarities between the controlled variants built in sampling.py."""
    cols = ["item_id", "sim_swap", "sim_move", "sim_swap_front", "sim_swap_end",
            "gender_shift_front", "gender_shift_end", "position_dependence", "position_shift"]
    if perturb is None or len(perturb) == 0 or P is None:
        return pd.DataFrame(columns=cols)
    row_of = {iid: r for r, iid in enumerate(item_ids)}
    pos = {(iid, v): r for r, (iid, v) in enumerate(zip(perturb["item_id"], perturb["variant"]))}
    items = [i for i in pd.unique(perturb["item_id"]) if i in row_of]

    def take(v):
        return P[[pos[(i, v)] for i in items]]

    out = pd.DataFrame({
        "item_id": items,
        "sim_swap": rowwise_cosine(X[[row_of[i] for i in items]], take("swap")),
        "sim_move": rowwise_cosine(take("front"), take("end")),
        "sim_swap_front": rowwise_cosine(take("front"), take("swap_front")),
        "sim_swap_end": rowwise_cosine(take("end"), take("swap_end")),
    })
    out["gender_shift_front"] = 1 - out["sim_swap_front"]
    out["gender_shift_end"] = 1 - out["sim_swap_end"]
    out["position_dependence"] = out["gender_shift_end"] - out["gender_shift_front"]
    out["position_shift"] = 1 - out["sim_move"]
    return out[cols]


def mean_ci(x, z: float = 1.96) -> tuple[float, float, float]:
    """Mean with a normal-approximation 95% interval."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (float("nan"),) * 3
    m = x.mean()
    half = z * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return float(m), float(m - half), float(m + half)


def summarize(X, labels, nbrs: np.ndarray, effects: pd.DataFrame) -> dict:
    out = {
        "n_items": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "neighbor_purity": float(neighbor_purity(nbrs, labels).mean()),
        "anisotropy": anisotropy(X),
        "n_gendered": int(len(effects)),
    }
    for col in ["gender_shift_front", "gender_shift_end", "position_dependence", "position_shift"]:
        m, lo, hi = mean_ci(effects[col]) if len(effects) else (float("nan"),) * 3
        out[col], out[f"{col}_lo"], out[f"{col}_hi"] = m, lo, hi
    return out
