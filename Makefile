PY ?= .venv/bin/python
PORT ?= 8000

.PHONY: venv install lint format test data eval serve docker-build docker-run clean

venv:            ## create .venv (uses uv if available)
	@command -v uv >/dev/null && uv venv --python 3.12 .venv || python3 -m venv .venv

install: venv    ## install package + dev deps (editable)
	@command -v uv >/dev/null && uv pip install --python $(PY) -e ".[dev]" || $(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

format:
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

test:
	$(PY) -m pytest

data:            ## write the synthetic dataset to data/synthetic
	$(PY) -m invoice_agent.synthetic.generator --n 400 --seed 7 --out data/synthetic

eval:            ## run the offline evaluation, write reports/
	$(PY) -m invoice_agent.evaluation.run --n 400 --seed 7 --out reports

serve:
	$(PY) -m uvicorn --factory invoice_agent.api.app:app_factory --reload --port $(PORT)

docker-build:
	docker build -t invoice-to-pay-agent .

docker-run:
	docker run --rm -p $(PORT):8000 --env-file .env.example invoice-to-pay-agent

clean:
	rm -rf .pytest_cache .ruff_cache data/synthetic **/__pycache__
