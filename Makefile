install:
	uv sync

run:
	uv run python -m src index

debug:
	uv run python -m pdb -m src index

clean:
	rm -rf src/__pycache__ __pycache__ .mypy_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
	    --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint
