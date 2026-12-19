PYTHON ?= python3
EVALUATOR ?= deterministic
SUITE ?= public
MAX_COST_USD ?= 15

.PHONY: install test bench bench-naive demo validate

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

validate:
	$(PYTHON) -m escrowbench validate --suite all

bench:
	$(PYTHON) -m escrowbench run --evaluator $(EVALUATOR) --suite $(SUITE) --max-cost-usd $(MAX_COST_USD)

bench-naive:
	$(PYTHON) -m escrowbench run --evaluator naive --suite public --max-cost-usd $(MAX_COST_USD) --output-prefix results/scoreboard-naive

demo: bench bench-naive

public-export:
	$(PYTHON) scripts/export_public.py
