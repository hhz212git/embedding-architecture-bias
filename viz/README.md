# Front end

Not started. `viz/data/` is written by `scripts/analyze.py` and committed; the front end only reads it.

## Data contract

Everything is aligned by row index into `items.json`.

| file | shape |
|---|---|
| `items.json` | `{"columns": [...], "rows": [[...], ...]}` — item_id, title, category, price, stars, reviews, gender_marker, gender_pos, in_pair |
| `models.json` | `[{key, family, pooling, hf_id, notes, neighbor_purity, anisotropy, gender_shift_front, gender_shift_end, position_dependence, position_shift, ..._lo, ..._hi}]` |
| `coords/<model>.json` | `{"x": [...], "y": [...]}`, layouts aligned to the reference model |
| `neighbors/<model>.json` | `[[row, ...], ...]`, k nearest neighbors per item |
| `gender_effects.json` | `{<model>: {"row": [...], "gender_shift_front": [...], "gender_shift_end": [...], "position_dependence": [...], "position_shift": [...]}}` |

## Planned views

- Small multiples, one scatterplot per model, colored by category. Hovering a product highlights it and its neighbors in every panel.
- Neighbor drill-down: a product's neighbors under each model, side by side.
- Dumbbell chart: gender shift with the term at the front vs. at the end, one row per model, with 95% intervals.
- Matched-pair view: distance between the men's and women's version of the same product, per model.
