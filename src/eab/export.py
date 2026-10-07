"""Write the viz-ready bundle: small JSON files the front end loads directly.

Everything is aligned by row index into items.json, so the front end joins
coords, neighbors and effects by position, not by id.

  items.json                  {"columns": [...], "rows": [[...], ...]}
  models.json                 [{key, family, pooling, hf_id, notes, <summary metrics>}, ...]
  coords/<model>.json         {"x": [...], "y": [...]}
  neighbors/<model>.json      [[row, row, ...], ...]   k nearest neighbors per item
  gender_effects.json         {<model>: {"row": [...], "gender_shift_front": [...], ...}}
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ITEM_COLUMNS = ["item_id", "title", "category", "price", "stars", "reviews",
                "gender_marker", "gender_pos", "in_pair"]
EFFECT_COLUMNS = ["gender_shift_front", "gender_shift_end", "position_dependence", "position_shift"]


def _clean(v):
    """JSON-safe scalar: numpy -> Python, NaN/inf/pd.NA -> null."""
    if isinstance(v, np.generic):
        v = v.item()
    if v is None or isinstance(v, (str, list, dict, tuple, bool)):
        return v
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def _dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"), default=_clean)


def _floats(a, nd: int = 4) -> list:
    return [_clean(round(float(x), nd)) for x in np.asarray(a, dtype=float)]


def export_bundle(out_dir: Path, items: pd.DataFrame, specs: dict, summaries: dict,
                  coords: dict, neighbors: dict, effects: dict) -> list[Path]:
    out_dir = Path(out_dir)
    written: list[Path] = []

    cols = [c for c in ITEM_COLUMNS if c in items.columns]
    rows = [[_clean(v) for v in r] for r in items[cols].astype(object).itertuples(index=False)]
    _dump({"columns": cols, "rows": rows}, out_dir / "items.json")
    written.append(out_dir / "items.json")

    models = []
    for key in coords:
        spec = {k: v for k, v in asdict(specs[key]).items() if k not in ("st_kwargs", "default")}
        models.append({**spec, **{k: _clean(v) for k, v in summaries[key].items()}})
    _dump(models, out_dir / "models.json")
    written.append(out_dir / "models.json")

    row_of = {iid: r for r, iid in enumerate(items["item_id"])}
    eff_out = {}
    for key in coords:
        xy = coords[key]
        _dump({"x": _floats(xy[:, 0]), "y": _floats(xy[:, 1])}, out_dir / "coords" / f"{key}.json")
        _dump(np.asarray(neighbors[key]).tolist(), out_dir / "neighbors" / f"{key}.json")
        written += [out_dir / "coords" / f"{key}.json", out_dir / "neighbors" / f"{key}.json"]
        e = effects.get(key)
        if e is not None and len(e):
            eff_out[key] = {"row": [row_of[i] for i in e["item_id"]],
                            **{c: _floats(e[c]) for c in EFFECT_COLUMNS}}
    _dump(eff_out, out_dir / "gender_effects.json")
    written.append(out_dir / "gender_effects.json")
    return written
