PYTHON ?= python3
RESULTS_DIR ?= results
RUN_NAME ?= smoke_custom_cnn
RUNS ?=
RUN = --results-dir "$(RESULTS_DIR)" --run-name "$(RUN_NAME)"
REPORT = reports/paired_20261227
OUTPUT_DIR ?= $(RESULTS_DIR)/figures

.PHONY: setup syntax test test-tensorflow lint quality data-check results-check smoke-train finalize evaluate audit compare smoke paired report

setup:
	$(PYTHON) -m venv .venv
	./.venv/bin/python -m pip install -e ".[dev]"

syntax:
	$(PYTHON) -m compileall -q src scripts tests

test:
	$(PYTHON) -m unittest discover -s tests -v

test-tensorflow:
	RUN_TENSORFLOW_TESTS=1 $(PYTHON) -m unittest discover -s tests -p 'test_*tensorflow.py' -v

lint:
	$(PYTHON) -m ruff check src scripts tests $(REPORT)

quality: syntax lint test

report:
	$(PYTHON) $(REPORT)/render.py --output-dir "$(OUTPUT_DIR)"

paired:
	PYTHON_BIN="$(PYTHON)" bash scripts/run_paired_training.sh

data-check:
	$(PYTHON) scripts/check_training_env.py --target train

results-check:
	$(PYTHON) scripts/check_training_env.py --target results $(RUN)

smoke: RUN_NAME := smoke_$(shell date +%Y%m%d_%H%M%S)

smoke-train:
	$(PYTHON) -m src.train $(RUN) --fast-dev-run --epochs 1 --monitor-metric macro_f1 --no-epoch-scale-tuning

finalize:
	$(PYTHON) scripts/finalize_run.py $(RUN) --ensemble-top-k 1 --tta-rounds 0

evaluate:
	$(PYTHON) -m src.evaluate $(RUN) --ensemble-top-k 1 --tta-rounds 0

audit:
	$(PYTHON) scripts/audit_data_integrity.py $(RUN)

compare:
	$(PYTHON) scripts/compare_runs.py --results-dir "$(RESULTS_DIR)" --runs "$(RUNS)"

smoke: smoke-train
	$(MAKE) finalize RUN_NAME="$(RUN_NAME)"
	$(MAKE) evaluate RUN_NAME="$(RUN_NAME)"
	$(MAKE) audit RUN_NAME="$(RUN_NAME)"
