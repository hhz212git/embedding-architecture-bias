# Local pipeline. Run inside the project's virtual environment (see README: Setup).
#   make test                      CPU tests, no downloads
#   make all                       download data, then sample, embed, analyze
#   make embed MODELS="qwen3-4b"   one stage for chosen models
#   make site-data                 refresh the website's data from the pipeline output
#   make site-data-country         the same for the country study
#   make site                      preview the website at http://localhost:8000 (PORT=8001 for another port)

PYTHON ?= python
MODELS ?= tfidf embeddinggemma-300m qwen3-0.6b
CATEGORIES ?= configs/categories.txt
N_PER_CATEGORY ?= 300
DEVICE ?=
PORT ?= 8000

MODEL_ARGS = $(foreach m,$(MODELS),--model $(m))
CATEGORY_ARGS = $(if $(wildcard $(CATEGORIES)),--categories $(CATEGORIES),)
DEVICE_ARGS = $(if $(DEVICE),--device $(DEVICE),)

.PHONY: install test data categories sample embed analyze all site-data site-data-country site

install:
	$(PYTHON) -m pip install -e ".[all]"

test:
	$(PYTHON) -m pytest -q

data:
	$(PYTHON) scripts/download_data.py

categories:
	$(PYTHON) scripts/list_categories.py --top 60

sample:
	$(PYTHON) scripts/build_sample.py --n-per-category $(N_PER_CATEGORY) $(CATEGORY_ARGS)

embed:
	$(PYTHON) scripts/embed.py $(MODEL_ARGS) $(DEVICE_ARGS)

analyze:
	$(PYTHON) scripts/analyze.py $(MODEL_ARGS)

all: data sample embed analyze

site-data:
	$(PYTHON) scripts/export_site.py

site-data-country:
	$(PYTHON) scripts/export_country_site.py

site:
	$(PYTHON) scripts/serve_site.py $(PORT)
