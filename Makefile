# Local pipeline. Run inside the project's virtual environment (see README: Setup).
#   make test                      CPU tests, no downloads
#   make all                       download data, then sample, embed, analyze
#   make embed MODELS="qwen3-4b"   one stage for chosen models

PYTHON ?= python
MODELS ?= tfidf embeddinggemma-300m qwen3-0.6b
CATEGORIES ?= configs/categories.txt
N_PER_CATEGORY ?= 300
DEVICE ?=

MODEL_ARGS = $(foreach m,$(MODELS),--model $(m))
CATEGORY_ARGS = $(if $(wildcard $(CATEGORIES)),--categories $(CATEGORIES),)
DEVICE_ARGS = $(if $(DEVICE),--device $(DEVICE),)

.PHONY: install test data categories sample embed analyze all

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
