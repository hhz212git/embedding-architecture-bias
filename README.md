# Embedding Architecture Bias

W209 Information Visualization final project — Howard Zhang, Eduardo Belluti, Ivan Perez.

Do embedding models built on different attention architectures represent the same products differently? We embed Amazon UK product titles with a bag-of-words control, a bidirectional encoder, and a causal decoder, then build an interactive visualization that makes the differences visible: where each model places a product, who its neighbors are, and how far it moves when a single gendered word changes or moves.

[Colab runner](https://colab.research.google.com/github/hhz212git/embedding-architecture-bias/blob/main/notebooks/colab_runner.ipynb) (runs the pipeline) · [Explore notebook](https://colab.research.google.com/github/hhz212git/embedding-architecture-bias/blob/main/notebooks/explore.ipynb) (charts of the results)

## The experiment

| key | family | pooling | size | model | role |
|---|---|---|---|---|---|
| `tfidf` | lexical (no attention) | none | — | scikit-learn TF-IDF, unigrams | control |
| `embeddinggemma-300m` | bidirectional | mean | 0.3B | google/embeddinggemma-300m (gated; document prompt) | main comparison |
| `qwen3-0.6b` | causal | last token | 0.6B | Qwen/Qwen3-Embedding-0.6B | main comparison |
| `qwen3-4b` | causal | last token | 4B | Qwen/Qwen3-Embedding-4B (float16 on a T4) | size check |
| `clip-b32` | multimodal (stretch) | end-of-text | — | sentence-transformers/clip-ViT-B-32 | stretch |

Both neural models in the main comparison are recent (2025), trained specifically to produce embeddings, and close in size. EmbeddingGemma started from a Gemma 3 decoder and was converted into a bidirectional encoder, so every token sees every other token; Qwen3-Embedding is a decoder that reads left to right. Each is used as its authors intend for documents: EmbeddingGemma with its document prompt (`title: none | text: `), Qwen3 with no instruction. The size check adds Qwen3-Embedding-4B; EmbeddingGemma has no larger sibling. Earlier lineups (`st5-large`, `st5-xl`, `mpnet`, `bge-base`) stay in the registry so those results can be reproduced.

For every title with exactly one gendered term ("Nike Men's Running Shoes"), `src/eab/gender.py` builds controlled variants: the term swapped ("Women's"), moved to the front, moved to the end, and swapped-and-moved. Each pair of variants differs in one thing only, so the metrics isolate one effect at a time:

- **gender shift** = 1 − cos(text, same text with the term swapped), measured with the term at the front and at the end
- **position dependence** = gender shift at end − gender shift at front. Causal attention with last-token pooling privileges the end of the sequence, so we expect this to be positive for the Qwen3 models and near zero for EmbeddingGemma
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
4. **Hugging Face token.** EmbeddingGemma is gated: sign in at huggingface.co, open google/embeddinggemma-300m and accept Google's license, then create a read token under Settings → Access Tokens.
5. **Colab Secrets** (key icon in Colab's left sidebar, notebook access on): `GITHUB_TOKEN`, `KAGGLE_API_TOKEN`, `HF_TOKEN`, and optionally `GIT_NAME` / `GIT_EMAIL`. An older `KAGGLE_USERNAME` + `KAGGLE_KEY` pair from a kaggle.json file also works.
6. **Shared data (optional).** To reuse one set of embeddings, Howard shares the Drive folder and the others add a shortcut to it in My Drive, so the same `DATA_ROOT` path works for everyone.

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
python scripts/analyze.py --model tfidf --projection pca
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
- [ ] Rerun with the new lineup (EmbeddingGemma-300M vs. Qwen3-Embedding-0.6B)
- [ ] Size check: add `qwen3-4b` to `MODELS` in the runner
- [ ] Front end in `viz/`: linked small multiples, neighbor drill-down, and a dumbbell chart of gender shift front vs. end per model
- [ ] Stretch: an LLM2Vec pair (same decoder weights with the causal mask removed) for a near-controlled architecture comparison
- [ ] Stretch: CLIP/SigLIP image arm using Amazon Berkeley Objects
