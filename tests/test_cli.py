"""Run the `sahi` command line tools end to end, each in its own process."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.ultralytics import download_yolo26n_model

COCO_UTILS = "tests/data/coco_utils"
COCO_EVALUATE = "tests/data/coco_evaluate"


def run_sahi(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "sahi.cli", *args], check=True)


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--no_sliced_prediction", "--source", f"{COCO_UTILS}/terrain1.jpg", "--novisual"],
        ["--source", "tests/data/", "--novisual"],
        ["--source", f"{COCO_UTILS}/terrain1.jpg", "--export_pickle", "--export_crop"],
        ["--source", f"{COCO_UTILS}/", "--novisual", "--dataset_json_path", f"{COCO_UTILS}/combined_coco.json"],
    ],
    ids=["standard", "folder", "export", "dataset"],
)
def test_predict(extra_args: list[str], tmp_path: Path) -> None:
    model_path = download_yolo26n_model()
    run_sahi(
        "predict",
        "--model_type",
        "ultralytics",
        "--model_path",
        model_path,
        "--image_size",
        "320",
        "--project",
        str(tmp_path),
        *extra_args,
    )


def test_coco_yolov5(tmp_path: Path) -> None:
    run_sahi(
        "coco",
        "yolov5",
        "--image_dir",
        f"{COCO_UTILS}/",
        "--dataset_json_path",
        f"{COCO_UTILS}/combined_coco.json",
        "--train_split",
        "0.9",
        "--project",
        str(tmp_path),
    )
    assert any(tmp_path.rglob("data.yml"))


def test_coco_evaluate(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    run_sahi(
        "coco",
        "evaluate",
        "--dataset_json_path",
        f"{COCO_EVALUATE}/dataset.json",
        "--result_json_path",
        f"{COCO_EVALUATE}/result.json",
        "--out_dir",
        str(tmp_path),
    )
    assert (tmp_path / "eval.json").exists()


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs sahi[plot]")
def test_coco_analyse(tmp_path: Path) -> None:
    pytest.importorskip("pycocotools")
    run_sahi(
        "coco",
        "analyse",
        "--dataset_json_path",
        f"{COCO_EVALUATE}/dataset.json",
        "--result_json_path",
        f"{COCO_EVALUATE}/result.json",
        "--out_dir",
        str(tmp_path),
    )
    assert any(tmp_path.rglob("*.png"))
