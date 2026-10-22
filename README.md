# Embedding Architecture Bias

W209 Information Visualization final project — Howard Zhang, Eduardo Belluti, Ivan Perez.

Do embedding models built on different attention architectures represent the same products differently? We embed Amazon UK product titles with a bag-of-words control, bidirectional encoders, and a causal decoder, then build an interactive visualization that makes the differences visible: where each model places a product, who its neighbors are, and how far it moves when a single gendered word changes or moves.

[Colab runner](https://colab.research.google.com/github/hhz212git/embedding-architecture-bias/blob/main/notebooks/colab_runner.ipynb) (runs the pipeline) · [Explore notebook](https://colab.research.google.com/github/hhz212git/embedding-architecture-bias/blob/main/notebooks/explore.ipynb) (charts of the results)

## The experiment

| key | family | pooling | model |
|---|---|---|---|
| `tfidf` | lexical (no attention) | none | scikit-learn TF-IDF, unigrams |
| `mpnet` | bidirectional | mean | sentence-transformers/all-mpnet-base-v2 |
| `bge-base` | bidirectional | CLS | BAAI/bge-base-en-v1.5 |
| `qwen3-0.6b` | causal | last token | Qwen/Qwen3-Embedding-0.6B |
| `clip-b32` | multimodal (stretch) | end-of-text | sentence-transformers/clip-ViT-B-32 |

For every title with exactly one gendered term ("Nike Men's Running Shoes"), `src/eab/gender.py` builds controlled variants: the term swapped ("Women's"), moved to the front, moved to the end, and swapped-and-moved. Each pair of variants differs in one thing only, so the metrics isolate one effect at a time:

- **gender shift** = 1 − cos(text, same text with the term swapped), measured with the term at the front and at the end
- **position dependence** = gender shift at end − gender shift at front. Causal attention with last-token pooling privileges the end of the sequence, so we expect this to be positive for `qwen3-0.6b` and near zero for the bidirectional models
- **position shift** = 1 − cos(term at front, term at end). TF-IDF ignores word order, so it is exactly 0 — the control that shows the measurement works
- **neighbor purity**: share of each item's 10 nearest neighbors in its own category
- **anisotropy**: mean cosine between random pairs; decoder embeddings often crowd into a narrow cone

Matched pairs (the same product sold as a men's and a women's version) are found automatically in `sampling.py` and added to the sample for the visualization.

## Layout

```
src/eab/          the pipeline as a package; all real logic lives here
  data.py         dataset loaders with column-alias handling
  gender.py       gendered-term detection, swap and move perturbations
  sampling.py     stratified sample, matched pairs, perturbation table
  encoders.py     model registry (architecture is a field) and encode()
  metrics.py      neighbor purity, anisotropy, gender/position effects
  project.py      UMAP/PCA layouts, Procrustes alignment across models
  export.py       JSON bundle for the front end
  pipeline.py     the three stages: build_sample, embed, analyze
  explore.py      Altair charts and tables for the explore notebook
scripts/          command-line wrappers for each stage
notebooks/        colab_runner.ipynb (pipeline), explore.ipynb (charts); experiments go in notebooks/scratch/ (ignored)
configs/          curated category list
tests/            CPU-only tests, no model downloads
viz/              front end; viz/data/ holds the committed bundle
```

## Where things run and where data lives

Code lives in this repo. Raw data and embedding matrices live on Google Drive under `MyDrive/embedding-architecture-bias/`, because they are too big for git and need to survive Colab disconnects. The only data committed is the small bundle in `viz/data/` that the front end loads.

The embed stage needs a GPU and runs in Colab. Sampling and analysis run anywhere.

## One-time setup (each person)

1. **Repo access.** Howard adds you as a collaborator.
2. **GitHub token.** github.com → Settings → Developer settings → Personal access tokens. Create a fine-grained token for this repository with Contents set to read and write. If GitHub won't offer this repository (fine-grained tokens can't always reach a repo owned by another personal account), create a classic token with the `repo` scope instead.
3. **Kaggle token.** kaggle.com → Settings → API → Generate New Token. Copy it right away; it is shown once.
4. **Colab Secrets** (key icon in Colab's left sidebar, notebook access on): `GITHUB_TOKEN`, `KAGGLE_API_TOKEN`, and optionally `GIT_NAME` / `GIT_EMAIL`. An older `KAGGLE_USERNAME` + `KAGGLE_KEY` pair from a kaggle.json file also works.
5. **Shared data (optional).** To reuse one set of embeddings, Howard shares the Drive folder and the others add a shortcut to it in My Drive, so the same `DATA_ROOT` path works for everyone.

Never paste a token into a notebook cell or commit one. Secrets keep them out of the notebook file.

## Running

**Colab:** open `notebooks/colab_runner.ipynb` and Run all. Each model's embeddings are cached on Drive, so rerunning after a disconnect skips finished models.

**Explore:** open `notebooks/explore.ipynb` and Run all. It reads the runner's output from Drive and draws the charts; a CPU runtime is enough. Distances are compared across models only after dividing by each model's typical distance between two random products, because some models crowd every embedding together.

**Locally (CPU):**

```bash
pip install -e ".[dev]"            # add ,data,neural,umap for the full stack
pytest -q
python scripts/download_data.py     # needs KAGGLE_API_TOKEN; saves to ./data/raw/amazon_uk
python scripts/list_categories.py
python scripts/build_sample.py --categories configs/categories.txt
python scripts/embed.py --model tfidf
python scripts/analyze.py --projection pca --reference tfidf
```

Set `EAB_DATA_ROOT` to keep data somewhere other than `./data`.

## Adding a model

Add one `ModelSpec` to `REGISTRY` in `src/eab/encoders.py` with its family and pooling. Anything sentence-transformers can load needs no other code.

## Working together

- One branch per workstream; merge to `main` through pull requests that someone else reviews.
- Put logic in `src/eab/` and keep notebooks thin. Python files diff and merge cleanly; notebooks don't.
- Clear notebook outputs before committing. Never commit data or tokens.

## Next steps

- [ ] Curate `configs/categories.txt` using `list_categories.py`
- [ ] Check whether the dataset splits clothing into men's/women's categories; if so use `--pairs-across-categories`
- [x] First full run on a Colab T4
- [x] Exploratory charts in the notebook (`explore.ipynb`)
- [ ] Front end in `viz/`: linked small multiples, neighbor drill-down, and a dumbbell chart of gender shift front vs. end per model
- [ ] Stretch: an LLM2Vec pair (same decoder weights with the causal mask removed) for a near-controlled architecture comparison
- [ ] Stretch: CLIP/SigLIP image arm using Amazon Berkeley Objects
