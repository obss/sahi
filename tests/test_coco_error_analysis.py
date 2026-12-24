import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pycocotools")
pytest.importorskip("matplotlib")

from sahi.scripts import coco_error_analysis

DATA = Path(__file__).parent / "data" / "coco_evaluate"


def analyse_classwise(tmp_path: Path, dataset: Path, result: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    # collect the precision arrays that get plotted for every class, drawing them is left to the CLI check
    plotted = {}

    def spy(rs: np.ndarray, ps: np.ndarray, out_dir: str, class_name: str, iou_type: str) -> list[str]:
        plotted[class_name] = ps.copy()
        return []

    monkeypatch.setattr(coco_error_analysis, "_makeplot", spy)
    coco_error_analysis.analyse(str(dataset), str(result), out_dir=str(tmp_path / "out"), no_extraplots=True)
    return plotted


def test_non_contiguous_category_ids(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # the fixture uses ids 0..79; keep the categories that have annotations and give them gapped ids starting at 1
    dataset = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    result = json.loads((DATA / "result.json").read_text(encoding="utf-8"))
    present = sorted({ann["category_id"] for ann in dataset["annotations"]})
    new_ids = {old_id: 2 * i + 1 for i, old_id in enumerate(present)}
    dataset["categories"] = [cat for cat in dataset["categories"] if cat["id"] in new_ids]
    for cat in dataset["categories"]:
        cat["id"] = new_ids[cat["id"]]
    result = [det for det in result if det["category_id"] in new_ids]
    for ann in dataset["annotations"] + result:
        ann["category_id"] = new_ids[ann["category_id"]]
    (tmp_path / "dataset.json").write_text(json.dumps(dataset), encoding="utf-8")
    (tmp_path / "result.json").write_text(json.dumps(result), encoding="utf-8")

    expected = analyse_classwise(tmp_path / "expected", DATA / "dataset.json", DATA / "result.json", monkeypatch)
    plotted = analyse_classwise(tmp_path / "gapped", tmp_path / "dataset.json", tmp_path / "result.json", monkeypatch)

    assert plotted.keys() == expected.keys()
    for class_name, ps in expected.items():
        np.testing.assert_array_equal(plotted[class_name], ps, err_msg=class_name)


@pytest.mark.parametrize(("supercategory", "precision"), [(None, 0.5), ("vehicle", 1.0)], ids=["none", "shared"])
def test_supercategory_confusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, supercategory: str | None, precision: float
) -> None:
    """A car detection on a bus is forgiven in the supercategory row only when both share one.

    A category without a supercategory is its own one. Without out_dir the plots go next to the result file.
    """
    categories = [{"id": 1, "name": "car"}, {"id": 2, "name": "bus"}]
    if supercategory is not None:
        for category in categories:
            category["supercategory"] = supercategory
    dataset = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 40, 40], "area": 1600, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [50, 50, 40, 40], "area": 1600, "iscrowd": 0},
        ],
        "categories": categories,
    }
    (tmp_path / "dataset.json").write_text(json.dumps(dataset))
    # the higher scored car is on the bus
    result = [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 40, 40], "score": 0.5},
        {"image_id": 1, "category_id": 1, "bbox": [50, 50, 40, 40], "score": 0.9},
    ]
    (tmp_path / "result.json").write_text(json.dumps(result))
    plotted = {}

    def spy(rs: np.ndarray, ps: np.ndarray, out_dir: str, class_name: str, iou_type: str) -> list[str]:
        plotted[class_name] = ps.copy()
        return [out_dir]

    monkeypatch.setattr(coco_error_analysis, "_makeplot", spy)
    export_paths = coco_error_analysis.analyse(
        str(tmp_path / "dataset.json"), str(tmp_path / "result.json"), no_extraplots=True, return_dict=True
    )

    assert export_paths is not None
    (curves_dir,) = export_paths["bbox"]["classwise"]["car"]["curves"]
    assert Path(curves_dir) == tmp_path / "coco_error_analysis" / "bbox"
    # rows: IoU 0.75, 0.5 and 0.1, then supercategory and any class confusion ignored
    best = plotted["car"][:, :, 0, 0].max(axis=1)
    assert best.tolist()[:5] == pytest.approx([0.5, 0.5, 0.5, precision, 1.0])


@pytest.mark.parametrize(
    ("kwargs", "missing", "error", "match"),
    [
        pytest.param({"type": "keypoints"}, None, ValueError, "res_type keypoints is not supported", id="type"),
        pytest.param({"areas": [1, 2]}, None, ValueError, "3 integers", id="areas"),
        pytest.param({}, "matplotlib", ModuleNotFoundError, "matplotlib not installed", id="no-matplotlib"),
    ],
)
def test_analyse_rejects_invalid_input(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, missing: str | None, error: type[Exception], match: str
) -> None:
    import importlib.util

    if missing is not None:
        find_spec = importlib.util.find_spec
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == missing else find_spec(name))
    with pytest.raises(error, match=match):
        coco_error_analysis.analyse(str(DATA / "dataset.json"), str(DATA / "result.json"), **kwargs)
