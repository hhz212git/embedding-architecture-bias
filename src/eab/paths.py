"""Where data lives, and where local settings come from.

Code is in git; data is not. Raw downloads and embedding matrices are large, so
they live under a data root outside version control.

Resolution order for the data root:
  1. EAB_DATA_ROOT environment variable (also read from the repo's .env file)
  2. <repo>/data

Point EAB_DATA_ROOT at another folder (an external drive, or a synced Google
Drive folder that already holds earlier runs) to reuse data without copying it.

REPO_ROOT assumes an editable install (pip install -e .), which keeps this file
inside the repo.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


def load_env(path: Path | None = None) -> list[str]:
    """Copy KEY=value lines from the repo's .env file into os.environ.

    Variables already set in the shell win, so a one-off `EAB_DATA_ROOT=... python ...`
    still overrides the file. Returns the names that were set. The file is gitignored:
    keep tokens (KAGGLE_API_TOKEN, HF_TOKEN) there, never in code or notebooks.
    """
    path = Path(path) if path else ENV_FILE
    if not path.is_file():
        return []
    loaded = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def data_root() -> Path:
    env = os.environ.get("EAB_DATA_ROOT")
    if env:
        return Path(env).expanduser()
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
