import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("pycocotools")
pytest.importorskip("matplotlib")

from sahi.scripts import coco_error_analysis
from tests.utils.coco import write_masks_with_boxes

DATA = Path(__file__).parent / "data" / "coco_evaluate"


def analyse_classwise(
    tmp_path: Path, dataset: Path, result: Path, monkeypatch: pytest.MonkeyPatch, **kwargs: Any
) -> dict:
    # collect the precision arrays that get plotted for every class, drawing them is left to the CLI check
    plotted = {}

    def spy(rs: np.ndarray, ps: np.ndarray, out_dir: str, class_name: str, iou_type: str) -> list[str]:
        plotted[class_name] = ps.copy()
        return []

    monkeypatch.setattr(coco_error_analysis, "_makeplot", spy)
    coco_error_analysis.analyse(str(dataset), str(result), out_dir=str(tmp_path / "out"), no_extraplots=True, **kwargs)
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


def test_segm_size_groups_use_mask_area(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset, result = write_masks_with_boxes(tmp_path)
    ps = analyse_classwise(tmp_path, dataset, result, monkeypatch, type="segm")["car"]
    # precision at IoU 0.5 for small and medium, the false positive counts against the small objects
    small, medium = ps[1, :, 1:3, 0].mean(axis=0)
    assert (small, medium) == pytest.approx((0.5, 1.0))
