"""Command-line interface for SAHI."""

from sahi import __version__ as sahi_version
from sahi.utils.cli import Command, run_cli

coco2yolo = Command("sahi.scripts.coco2yolo", "main")
coco_app = {
    "evaluate": Command("sahi.scripts.coco_evaluation", "evaluate"),
    "analyse": Command("sahi.scripts.coco_error_analysis", "analyse"),
    "fiftyone": Command("sahi.scripts.coco2fiftyone", "main"),
    "slice": Command("sahi.scripts.slice_coco", "slicer"),
    "yolo": coco2yolo,
    "yolov5": coco2yolo,
}

sahi_app = {
    "predict": Command("sahi.predict", "predict"),
    "predict-fiftyone": Command("sahi.predict", "predict_fiftyone"),
    "coco": coco_app,
    "version": sahi_version,
    "env": Command("sahi.utils.import_utils", "print_environment_info"),
}


def app() -> None:
    """Cli app."""
    run_cli(sahi_app)


if __name__ == "__main__":
    app()
