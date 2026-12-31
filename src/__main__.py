"""Entry point: uv run python -m src <command> [options]."""

import fire

from src.cli import RagCLI


def main() -> None:
    """Start the Fire command-line interface."""
    fire.Fire(RagCLI)


if __name__ == "__main__":
    main()
