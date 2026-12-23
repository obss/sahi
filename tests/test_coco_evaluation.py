import json
from pathlib import Path
from typing import Any, Literal

import pytest

from sahi.scripts.coco_evaluation import evaluate
from tests.utils.coco import write_masks_with_boxes

pytest.importorskip("pycocotools")
pytest.importorskip("ultrafast_pycocotools")

DATA = Path(__file__).parent / "data" / "coco_evaluate"


Backend = Literal["pycocotools", "ultrafast"]


def run(tmp_path: Path, result: Path, backend: Backend, dataset: Path = DATA / "dataset.json", **kwargs: Any) -> dict:
    output = evaluate(
        str(dataset),
        str(result),
        out_dir=str(tmp_path / backend),
        backend=backend,
        return_dict=True,
        **kwargs,
    )
    assert output is not None
    return output["eval_results"]


@pytest.mark.parametrize("max_detections", [1, 500])
@pytest.mark.parametrize("iou_thrs", [None, 0.5, [0.5, 0.75]])
def test_backends_match(tmp_path: Path, max_detections: int, iou_thrs: float | list[float] | None) -> None:
    kwargs: dict[str, Any] = dict(max_detections=max_detections, iou_thrs=iou_thrs, classwise=True)
    assert run(tmp_path, DATA / "result.json", "pycocotools", **kwargs) == run(
        tmp_path, DATA / "result.json", "ultrafast", **kwargs
    )


@pytest.mark.parametrize("backend", ["pycocotools", "ultrafast"])
def test_empty_results(tmp_path: Path, backend: Backend) -> None:
    result = tmp_path / "result.json"
    result.write_text("[]")
    assert run(tmp_path, result, backend) == {}


def test_segm_backends_match(tmp_path: Path) -> None:
    # the fixture has no masks, so give every box a rectangle polygon
    paths = []
    for name, key in (("dataset.json", "annotations"), ("result.json", None)):
        data = json.loads((DATA / name).read_text())
        for item in data[key] if key else data:
            x, y, w, h = item["bbox"]
            item["segmentation"] = [[x, y, x + w, y, x + w, y + h, x, y + h]]
        paths.append(tmp_path / name)
        paths[-1].write_text(json.dumps(data))
    dataset, result = paths
    kwargs: dict[str, Any] = dict(dataset=dataset, type="segm", classwise=True)
    assert run(tmp_path, result, "pycocotools", **kwargs) == run(tmp_path, result, "ultrafast", **kwargs)


@pytest.mark.parametrize("backend", ["pycocotools", "ultrafast"])
def test_segm_size_groups_use_mask_area(tmp_path: Path, backend: Backend) -> None:
    dataset, result = write_masks_with_boxes(tmp_path)
    scores = run(tmp_path, result, backend, dataset=dataset, type="segm")
    # the false positive counts against the small objects, not the medium ones
    assert (scores["segm_mAP_s"], scores["segm_mAP_m"]) == (0.5, 1.0)


def test_non_ascii_category_names(tmp_path: Path) -> None:
    # COCO files are UTF-8, whatever the platform's default encoding is
    data = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    name = "собака"
    data["categories"][0]["name"] = name
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    results = run(tmp_path, DATA / "result.json", "pycocotools", dataset=dataset, classwise=True)

    assert f"bbox_{name}_mAP50" in results["results_per_category"]


def test_classwise_ap_ignores_category_list_order(tmp_path: Path) -> None:
    # the same dataset with its categories listed in reverse id order
    data = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    data["categories"] = data["categories"][::-1]
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(data))

    expected = run(tmp_path, DATA / "result.json", "pycocotools", classwise=True)["results_per_category"]
    results = run(tmp_path, DATA / "result.json", "pycocotools", dataset=dataset, classwise=True)

    assert results["results_per_category"] == expected
