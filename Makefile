.PHONY: setup lint typecheck test smoke pipeline report serve demo docker-build fmt cov
PROFILE ?= smoke
UV ?= uv

setup:  ## Install dependencies and git hooks
	$(UV) sync --extra judge --extra demo
	$(UV) run pre-commit install || true

fmt:
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

lint:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

typecheck:
	$(UV) run mypy src

test:  ## Unit + integration tests with coverage gate (>= 85%)
	$(UV) run pytest tests/unit tests/integration --cov=semrec --cov-report=term-missing:skip-covered --cov-fail-under=85

smoke:  ## Full pipeline on synthetic data + regression gates + API call (CPU, < 10 min)
	$(UV) run pytest tests/e2e -m e2e -x -q

pipeline:  ## make pipeline PROFILE=dev|full
	$(UV) run semrec pipeline --profile $(PROFILE) --tracker mlflow --ablations

report:
	$(UV) run semrec report --profile $(PROFILE) --update-readme

serve:
	$(UV) run semrec serve

demo:
	$(UV) run semrec demo

docker-build:
	docker build -f docker/Dockerfile.cpu -t semrec:cpu .
