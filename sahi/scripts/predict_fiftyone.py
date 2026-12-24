"""Command-line interface for SAHI predictions with FiftyOne integration."""

from sahi.predict import predict_fiftyone
from sahi.utils.cli import run_cli


def main() -> None:
    """Run SAHI prediction with FiftyOne visualization via command-line interface."""
    run_cli(predict_fiftyone)


if __name__ == "__main__":
    main()
