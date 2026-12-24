"""Command-line interface for SAHI object detection predictions."""

from sahi.predict import predict
from sahi.utils.cli import run_cli


def main() -> None:
    """Run SAHI prediction via command-line interface."""
    run_cli(predict)


if __name__ == "__main__":
    main()
