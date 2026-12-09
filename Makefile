.PHONY: test experiments figures all

PYTHON ?= python

test:
	$(PYTHON) -m pytest

experiments:
	$(PYTHON) scripts/run_experiments.py

figures:
	$(PYTHON) scripts/make_figures.py

all: test experiments figures
