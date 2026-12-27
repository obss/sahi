"""Run the `sahi` command line tools end to end, and the command line runner on small functions."""

import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from sahi.cli import app, sahi_app
from sahi.scripts.predict import main as predict_main
from sahi.scripts.predict_fiftyone import main as predict_fiftyone_main
from sahi.utils.cli import parse_value, run_cli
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


@pytest.mark.parametrize("debug", [False, True], ids=["default", "sahi-debug"])
def test_sahi_debug_enables_debug_logs(debug: bool) -> None:
    """SAHI_DEBUG lowers the sahi logger to the debug level when it is first imported."""
    env = {key: value for key, value in os.environ.items() if key != "SAHI_DEBUG"}
    if debug:
        env["SAHI_DEBUG"] = "1"
    code = "from sahi.logger import logger; logger.debug('debug line'); logger.info('info line')"
    result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env)
    assert "info line" in result.stderr
    assert ("debug line" in result.stderr) == debug


def test_coco_slice(tmp_path: Path) -> None:
    run_cli(
        sahi_app,
        [
            "coco",
            "slice",
            "--image_dir",
            COCO_UTILS,
            "--dataset_json_path",
            f"{COCO_UTILS}/terrain1_coco.json",
            "--slice_size",
            "1024",
            "--output_dir",
            str(tmp_path),
        ],
    )
    assert (tmp_path / "terrain1_coco_1024_02.json").is_file()
    assert len(list((tmp_path / "terrain1_coco_images_1024_02").iterdir())) == 6


def _command(count: int, name: str = "x", *rest: int, flag: bool = True, items: list | None = None) -> dict:
    """Return the arguments it got.

    More text that the usage line leaves out.
    """
    return {"count": count, "name": name, "rest": list(rest), "flag": flag, "items": items}


def _kwargs_command(**kwargs: object) -> object:
    return kwargs.get("value", kwargs)


COMMANDS = {
    "command": _command,
    "kwargs": _kwargs_command,
    "version": "1.2.3",
    "group": {"inner": lambda: ["a", {"b": 1}, object]},
}


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        pytest.param([], "Usage: sahi <command|kwargs|version|group>", id="no-command"),
        pytest.param(["--help"], "Usage: sahi <command|kwargs|version|group>", id="help"),
        pytest.param(["group", "-h"], "Usage: sahi group <inner>", id="group-help"),
        pytest.param(["version"], "1.2.3", id="value"),
        pytest.param(
            ["command", "--help"],
            "Usage: sahi command --count [--name='x'] [REST ...] [--flag=True] [--items=None]\n\n"
            "Return the arguments it got.",
            id="command-help",
        ),
        pytest.param(
            ["command", "1"],
            "count: 1\nname:  x\nrest:  []\nflag:  true\nitems: null",
            id="positional",
        ),
        pytest.param(
            ["command", "--count=2", "--name", "y", "--noflag", "--items", "[person, car]"],
            'count: 2\nname:  y\nrest:  []\nflag:  false\nitems: ["person", "car"]',
            id="flags",
        ),
        pytest.param(
            ["command", "1", "two", "3", "4", "--flag"],
            "count: 1\nname:  two\nrest:  [3, 4]\nflag:  true\nitems: null",
            id="rest",
        ),
        pytest.param(
            ["command", "1", "--items", "traffic light"],
            'count: 1\nname:  x\nrest:  []\nflag:  true\nitems: ["traffic light"]',
            id="one-item",
        ),
        pytest.param(
            ["command", "1", "--items=0"], "count: 1\nname:  x\nrest:  []\nflag:  true\nitems: [0]", id="one-number"
        ),
        pytest.param(
            ["command", "1", "--items", "person,traffic light"],
            'count: 1\nname:  x\nrest:  []\nflag:  true\nitems: ["person", "traffic light"]',
            id="comma-items",
        ),
        pytest.param(["kwargs", "--anything", "a b", "--nothing"], "anything: a b\nthing:    false", id="kwargs"),
        pytest.param(["kwargs", "--value", "(1, 'a\\nb')"], '[1, "a\\nb"]', id="tuple"),
        pytest.param(["kwargs", "--value", "{}"], "{}", id="empty-dict"),
        pytest.param(["kwargs", "--value", "7"], "7", id="number"),
        pytest.param(["kwargs", "--value", "None"], "", id="none"),
        pytest.param(["group", "inner"], "a\n{\"b\": 1}\n<class 'object'>", id="list"),
    ],
)
def test_run_cli(args: list[str], expected: str, capsys: pytest.CaptureFixture) -> None:
    """Commands are picked from nested dicts and called with flags and words, like fire did."""
    run_cli(COMMANDS, args)
    assert capsys.readouterr().out.rstrip("\n") == expected


@pytest.mark.parametrize(
    ("args", "error"),
    [
        pytest.param(["missing"], "unknown command missing", id="unknown-command"),
        pytest.param(["command", "--size", "1"], "unknown flag --size", id="unknown-flag"),
        pytest.param(["command"], "missing a required argument: 'count'", id="missing-argument"),
    ],
)
def test_run_cli_rejects_invalid_input(args: list[str], error: str, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exc_info:
        run_cli(COMMANDS, args)
    assert exc_info.value.code == 2
    assert f"ERROR: {error}\nUsage: sahi" in capsys.readouterr().err


@pytest.mark.parametrize(("text", "value"), [("1", 1), ("[a, b]", ["a", "b"]), ("a b", "a b"), ("-", "-")])
def test_parse_value(text: str, value: object) -> None:
    assert parse_value(text) == value


@pytest.mark.parametrize(
    ("main", "flag"),
    [
        (predict_main, "--source"),
        (predict_fiftyone_main, "--dataset_json_path"),
        (app, "<predict|predict-fiftyone|coco|version|env>"),
    ],
)
def test_entry_points_print_usage(
    main: Callable[[], None], flag: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(sys, "argv", ["sahi", "--help"])
    main()
    usage = capsys.readouterr().out
    assert usage.startswith("Usage: sahi ")
    assert flag in usage
