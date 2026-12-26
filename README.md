# Embedding Architecture Bias

Do embedding models built on different attention architectures represent the same products differently? We embed Amazon UK product titles with a bidirectional encoder, a causal decoder and a bag-of-words control, make controlled edits to the titles, and measure how far each model moves a product and how many of its nearest neighbors change.

The results are written up as scrolling data stories at https://hhz212git.github.io/embedding-architecture-bias/ (source in `docs/`).

Everything runs locally: an NVIDIA GPU, an Apple Silicon Mac (Metal, `mps`) or the CPU. `make all` runs the pipeline; `notebooks/explore.ipynb` charts the results.

## The experiment

| key | family | pooling | size | model | role |
|---|---|---|---|---|---|
| `tfidf` | lexical (no attention) | none | — | scikit-learn TF-IDF, unigrams | control |
| `embeddinggemma-300m` | bidirectional | mean | 0.3B | google/embeddinggemma-300m (gated; document prompt) | main comparison |
| `qwen3-0.6b` | causal | last token | 0.6B | Qwen/Qwen3-Embedding-0.6B | main comparison |
| `qwen3-4b` | causal | last token | 4B | Qwen/Qwen3-Embedding-4B (float16 on NVIDIA GPUs, float32 elsewhere) | size check |
| `clip-b32` | multimodal (stretch) | end-of-text | — | sentence-transformers/clip-ViT-B-32 | stretch |

Both neural models in the main comparison are recent (2025), trained specifically to produce embeddings, and close in size. EmbeddingGemma started from a Gemma 3 decoder and was converted into a bidirectional encoder, so every token sees every other token; Qwen3-Embedding is a decoder that reads left to right. Each is used as its authors intend for documents: EmbeddingGemma with its document prompt (`title: none | text: `), Qwen3 with no instruction. The size check adds Qwen3-Embedding-4B; EmbeddingGemma has no larger sibling. Earlier lineups (`st5-large`, `st5-xl`, `mpnet`, `bge-base`) stay in the registry so those results can be reproduced.

For every title with exactly one gendered term ("Nike Men's Running Shoes"), `src/eab/gender.py` builds controlled variants: the term swapped ("Women's"), moved to the front, moved to the end, and swapped-and-moved. Each pair of variants differs in one thing only, so the metrics isolate one effect at a time:

- **gender shift** = 1 − cos(text, same text with the term swapped), measured with the term at the front and at the end
- **position dependence** = gender shift at end − gender shift at front. Causal attention with last-token pooling privileges the end of the sequence, so we expect this to be positive for the Qwen3 models and near zero for EmbeddingGemma
- **position shift** = 1 − cos(term at front, term at end). TF-IDF ignores word order, so it is exactly 0 — the control that shows the measurement works
- **neighbor purity**: share of each item's 10 nearest neighbors in its own category
- **anisotropy**: mean cosine between random pairs; decoder embeddings often crowd into a narrow cone

Matched pairs (the same product sold as a men's and a women's version) are found automatically in `sampling.py` and added to the sample.

## Layout

```
src/eab/          the pipeline as a package; all real logic lives here
  data.py         dataset loaders with column-alias handling
  gender.py       gendered-term detection, swap and move perturbations
  sampling.py     stratified sample, matched pairs, perturbation table
  encoders.py     model registry (architecture is a field) and encode()
  metrics.py      neighbor purity, anisotropy, gender/position effects
  project.py      UMAP/PCA layouts, Procrustes alignment across models
  export.py       JSON bundle of metrics, layouts and neighbors (viz/data/)
  pipeline.py     the three stages: build_sample, embed, analyze
  explore.py      Altair charts and tables for the explore notebook
scripts/          command-line wrappers for each stage
notebooks/        run_pipeline.ipynb (pipeline, step by step), explore.ipynb (charts); experiments go in notebooks/scratch/ (ignored)
configs/          curated category list
tests/            CPU-only tests, no model downloads
viz/              viz/data/ receives the JSON bundle from `make analyze` (gitignored)
docs/             the public website (GitHub Pages): a homepage and one scrolling story per study, e.g. docs/gendered-word-order/
Makefile          one target per stage: make data, sample, embed, analyze, all, test, site-data, site
.env.example      template for .env (tokens and data location; .env is gitignored)
```

## Where things run and where data lives

Code lives in this repo. Raw data and embedding matrices live under `data/` (gitignored), or wherever `EAB_DATA_ROOT` points, because they are too big for git. The only data committed is what the website needs, in `docs/<study>/data/`.

The embed stage picks its device automatically: an NVIDIA GPU (`cuda`), then Apple Silicon (`mps`), then the CPU. On Apple Silicon every model runs in float32; float16 is used only on NVIDIA GPUs. The main comparison (TF-IDF, EmbeddingGemma-300M, Qwen3-Embedding-0.6B) fits easily on any recent Mac. The `qwen3-4b` size check needs about 16 GB of free memory in float32. Sampling and analysis run on the CPU.

## Setup (once per machine)

Python 3.10 or newer. The commands below have no inline comments on purpose: zsh, the default macOS shell, doesn't treat `#` as a comment when you paste commands, so a trailing comment would be passed to the command as arguments.

```bash
cd embedding-architecture-bias
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
make test
cp .env.example .env
```

`pip install -e ".[all]"` brings in torch, sentence-transformers, UMAP, Altair, a Jupyter kernel and the Kaggle CLI. `make test` runs on the CPU and downloads nothing. Then open `.env` and fill it in:

1. **Kaggle token.** kaggle.com → Settings → API → Generate New Token, saved as `KAGGLE_API_TOKEN`. A token at `~/.kaggle/access_token` or an older `~/.kaggle/kaggle.json` also works.
2. **Hugging Face token.** EmbeddingGemma is gated: sign in at huggingface.co, open google/embeddinggemma-300m and accept Google's license, then create a read token under Settings → Access Tokens and save it as `HF_TOKEN`. Running `hf auth login` once instead also works.
3. **Data location (optional).** `EAB_DATA_ROOT` keeps data outside the repo, for example on an external drive or in a synced Google Drive folder that already holds earlier runs.

Never paste a token into code, a notebook cell or a commit.

In VS Code, pick `.venv` as the Python interpreter and as the kernel for the notebooks.

## Running

```bash
source .venv/bin/activate
make data
make categories
make sample
make embed
make analyze
```

| target | what it does |
|---|---|
| `make data` | downloads the Amazon UK dataset (once) |
| `make categories` | lists item counts and the share of single-gender titles per category |
| `make sample` | builds the sample from `configs/categories.txt` if it exists, else 20 random categories |
| `make embed` | embeds with each model; finished models are cached and skipped on a rerun |
| `make analyze` | computes metrics, layouts and the viz bundle |

`make all` runs data, sample, embed and analyze in order. Choose models with `MODELS="tfidf qwen3-0.6b"`, force a device with `DEVICE=cpu`, or call the scripts directly:

```bash
python scripts/embed.py --model qwen3-4b --force
python scripts/analyze.py --model tfidf --projection pca
```

`notebooks/run_pipeline.ipynb` runs the same stages one cell at a time. **Explore:** open `notebooks/explore.ipynb` and run all; it reads the pipeline's output from the data root. Distances are compared across models only after dividing by each model's typical distance between two random products, because some models crowd every embedding together.

## Website

The studies are written up as scrolling data stories in `docs/`: plain HTML, CSS and JavaScript with [D3](https://d3js.org) and [Scrollama](https://github.com/russellsamora/scrollama) loaded from a CDN, so there is no build step. `docs/index.html` is the homepage. Each study has its own folder (`docs/gendered-word-order/` for the Gendered Word Order Study) with an `index.html`, a script that draws the charts, and JSON files of results. The tabs at the top of every page come from the list of studies in `docs/assets/site.js`; to add a study, add it there and give it a card on the homepage.

After a pipeline run, refresh the story's data and preview the site:

```bash
make site-data
make site
```

Then open http://localhost:8000 in a browser. `make site-data` runs `scripts/export_site.py`, which reads the pipeline output under the data root and rewrites `docs/gendered-word-order/data/move.json`. It also writes `docs/gendered-word-order/data/space.json`, the 3D UMAP layouts behind the story's 3D view; that step needs umap-learn (included in `.[all]`), and `python scripts/export_site.py --skip-space` leaves the existing file alone. Finally it writes `docs/gendered-word-order/data/search.json`, the shopper searches behind Chapter 5 (`--query`, default "Kids camera for boys"). That step needs a local list of searches, `configs/search_queries.csv`, which isn't in the repository; without it the step is skipped and the existing file is left alone, as with `--skip-search`.

The Country/Nationality Bias Study (`docs/country-nationality-bias/`) has its own export: `make site-data-country` runs `scripts/export_country_site.py`, which rebuilds the results from the embeddings `notebooks/country_study2.ipynb` cached and rewrites `docs/country-nationality-bias/data/country.json`. It loads no model and takes a minute or two.

To publish, push to GitHub and turn on Pages once: Settings → Pages → Build and deployment → Deploy from a branch → `main` and `/docs`. The site appears at https://hhz212git.github.io/embedding-architecture-bias/ (Pages on a private repository needs a paid GitHub plan, so make the repository public first).

## Adding a model

Add one `ModelSpec` to `REGISTRY` in `src/eab/encoders.py` with its family and pooling. Anything sentence-transformers can load needs no other code.

## Conventions

- Put logic in `src/eab/` and keep notebooks thin. Python files diff and merge cleanly; notebooks don't.
- Clear notebook outputs before committing. Never commit data or tokens.

## Next steps

- [ ] Curate `configs/categories.txt` using `list_categories.py`
- [ ] Check whether the dataset splits clothing into men's/women's categories; if so use `--pairs-across-categories`
- [x] First full run (Colab T4, before the move to local runs)
- [x] Exploratory charts in the notebook (`explore.ipynb`)
- [x] Rerun with the new lineup (EmbeddingGemma-300M vs. Qwen3-Embedding-0.6B)
- [x] Gendered Word Order Study, published on the website
- [ ] Size check: add `qwen3-4b` to `MODELS` in the runner
- [ ] Stretch: an LLM2Vec pair (same decoder weights with the causal mask removed) for a near-controlled architecture comparison
- [ ] Stretch: CLIP/SigLIP image arm using Amazon Berkeley Objects
