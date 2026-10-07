"""Where data lives.

Code is in git; data is not. Raw downloads and embedding matrices are large, so
in Colab they live on Google Drive and survive runtime resets. Only the small,
viz-ready bundle in viz/data/ is committed.

Resolution order for the data root:
  1. EAB_DATA_ROOT environment variable (the Colab notebook sets this)
  2. Google Drive, if it is mounted at /content/drive
  3. <repo>/data for local work

REPO_ROOT assumes an editable install (pip install -e .), which keeps this file
inside the repo.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DRIVE_DEFAULT = Path("/content/drive/MyDrive/embedding-architecture-bias")


def data_root() -> Path:
    env = os.environ.get("EAB_DATA_ROOT")
    if env:
        return Path(env).expanduser()
    if Path("/content/drive/MyDrive").is_dir():
        return DRIVE_DEFAULT
    return REPO_ROOT / "data"


def _ensure(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir() -> Path:
    return _ensure(data_root() / "raw")


def interim_dir() -> Path:
    return _ensure(data_root() / "interim")


def embeddings_dir() -> Path:
    return _ensure(interim_dir() / "embeddings")


def viz_data_dir() -> Path:
    return _ensure(REPO_ROOT / "viz" / "data")
