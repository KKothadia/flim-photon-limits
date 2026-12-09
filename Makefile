.PHONY: test experiments figures all

PYTHON ?= python

test:
	$(PYTHON) -m pytest

experiments:
	PYTHONPATH=src $(PYTHON) scripts/run_experiments.py

figures:
	PYTHONPATH=src $(PYTHON) scripts/make_figures.py

all: test experiments figures
