.PHONY: setup lint test run-mnist run-keras run-imdb

setup:
	uv sync

lint:
	uv run ruff check src scripts tests

test:
	uv run pytest -v

run-mnist:
	uv run python scripts/run_pytorch_mnist.py --config configs/pytorch_mnist.yaml

run-keras:
	uv run python scripts/run_keras_apis.py --config configs/keras_models.yaml

run-imdb:
	uv run python scripts/run_imdb_embeddings.py --config configs/imdb_embeddings.yaml
