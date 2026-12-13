# Data

Nothing in this folder except this file is committed. The pipeline uses it as the data root unless `EAB_DATA_ROOT` (in your shell or the repo's `.env`) points elsewhere.

```
raw/amazon_uk/            Kaggle: asaniczka/amazon-uk-products-dataset-2023
interim/
  sample.csv              the working sample, with gender_marker, gender_pos, in_pair
  pairs.csv               matched men's/women's versions of the same product
  perturbations.csv       controlled variants: one row per (item, variant)
  sample_stats.json
  summary.csv             one row of metrics per model
  embeddings/
    <model>.npy|.npz      item embeddings, rows aligned with sample.csv
    <model>__perturb.*    perturbation embeddings, rows aligned with perturbations.csv
    <model>__meta.json    model, dimensions, runtime, library versions
```
