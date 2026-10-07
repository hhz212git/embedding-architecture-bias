"""Save and load embedding matrices: dense as .npy, sparse (TF-IDF) as .npz.

Paths are built by appending the suffix, never with Path.with_suffix, because
model keys contain dots ("qwen3-0.6b") that with_suffix would treat as an
extension.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse


def _with(stem: Path, suffix: str) -> Path:
    stem = Path(stem)
    return stem.parent / (stem.name + suffix)


def save_matrix(stem: Path, X) -> Path:
    if sparse.issparse(X):
        path = _with(stem, ".npz")
        sparse.save_npz(path, sparse.csr_matrix(X, dtype=np.float32))
    else:
        path = _with(stem, ".npy")
        np.save(path, np.asarray(X, dtype=np.float32))
    return path


def matrix_exists(stem: Path) -> bool:
    return _with(stem, ".npy").exists() or _with(stem, ".npz").exists()


def load_matrix(stem: Path):
    dense, sp = _with(stem, ".npy"), _with(stem, ".npz")
    if dense.exists():
        return np.load(dense)
    if sp.exists():
        return sparse.load_npz(sp).tocsr()
    raise FileNotFoundError(f"No embedding matrix at {dense} or {sp}")
