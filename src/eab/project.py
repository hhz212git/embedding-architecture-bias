"""2D (and 3D) layouts for the small multiples.

UMAP layouts from separate runs are not comparable point-for-point: each model's
layout comes out arbitrarily rotated and reflected. align_to() removes that with
an orthogonal Procrustes fit to a reference model, so the same product sits in
roughly the same place across panels unless the models genuinely disagree.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.linalg import orthogonal_procrustes


def reduce(X, method: str = "umap", seed: int = 0, n_pre: int = 50, dims: int = 2) -> np.ndarray:
    """A dims-dimensional layout: PCA (TruncatedSVD for sparse TF-IDF) to n_pre dimensions, then UMAP or PCA."""
    from sklearn.decomposition import PCA, TruncatedSVD

    n = X.shape[0]
    if sparse.issparse(X):
        k = max(dims, min(n_pre, X.shape[1] - 1, n - 1))
        Z = TruncatedSVD(n_components=k, random_state=seed).fit_transform(X)
    else:
        Z = np.asarray(X, dtype=np.float32)
        if Z.shape[1] > n_pre:
            Z = PCA(n_components=min(n_pre, n - 1), random_state=seed).fit_transform(Z)
    if method == "pca":
        return PCA(n_components=dims, random_state=seed).fit_transform(Z).astype(np.float32)
    if method == "umap":
        import umap

        reducer = umap.UMAP(n_components=dims, metric="cosine", n_neighbors=15, min_dist=0.1,
                            random_state=seed)
        return reducer.fit_transform(Z).astype(np.float32)
    raise ValueError(f"Unknown projection method '{method}' (use 'umap' or 'pca')")


def reduce_2d(X, method: str = "umap", seed: int = 0, n_pre: int = 50) -> np.ndarray:
    return reduce(X, method=method, seed=seed, n_pre=n_pre, dims=2)


def align_to(reference: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Rotate/reflect, scale and shift Y to best match reference (same row order)."""
    mu_r, mu_y = reference.mean(axis=0), Y.mean(axis=0)
    R0, Y0 = reference - mu_r, Y - mu_y
    nr, ny = np.linalg.norm(R0), np.linalg.norm(Y0)
    if nr == 0 or ny == 0:
        return Y.copy()
    rot, _ = orthogonal_procrustes(Y0 / ny, R0 / nr)
    return ((Y0 / ny) @ rot * nr + mu_r).astype(np.float32)
