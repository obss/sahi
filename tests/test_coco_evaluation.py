import json
from pathlib import Path
from typing import Any, Literal

import pytest

from sahi.scripts.coco_evaluation import evaluate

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


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        pytest.param({"metric": "proposal"}, KeyError, "metric proposal is not supported", id="metric"),
        pytest.param({"areas": [1, 2]}, ValueError, "3 integers", id="areas"),
        pytest.param({"metric_items": "AR@10"}, KeyError, "metric item AR@10 is not supported", id="metric-item"),
    ],
)
def test_evaluate_core_rejects_invalid_input(kwargs: dict, error: type[Exception], match: str) -> None:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from sahi.scripts.coco_evaluation import evaluate_core

    with pytest.raises(error, match=match):
        evaluate_core(str(DATA / "dataset.json"), str(DATA / "result.json"), COCO, COCOeval, **kwargs)


def test_evaluate_core_defaults(tmp_path: Path) -> None:
    """Known metric items pass, and the results are written next to the result file."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from sahi.scripts.coco_evaluation import evaluate_core

    result = tmp_path / "result.json"
    result.write_text((DATA / "result.json").read_text())
    output = evaluate_core(str(DATA / "dataset.json"), str(result), COCO, COCOeval, metric_items=["mAP", "mAP50"])
    assert output["export_path"] == str(tmp_path / "eval.json")
    assert json.loads((tmp_path / "eval.json").read_text()) == output["eval_results"]


def test_summarize_recall_per_iou_and_category() -> None:
    """Recall at one IoU threshold and category is the mean of that slice of the recall array."""
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    from sahi.scripts.coco_evaluation import _cocoeval_summarize

    coco_gt = COCO(str(DATA / "dataset.json"))
    coco_eval: Any = COCOeval(coco_gt, coco_gt.loadRes(str(DATA / "result.json")), "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    recall = coco_eval.eval["recall"][0, :, 0, 2]  # IoU 0.5, every category, all areas, 100 detections
    category = int(np.flatnonzero(recall > -1)[0])

    value = _cocoeval_summarize(coco_eval, ap=0, iouThr=0.5, catIdx=category, maxDets=100)

    assert value == recall[category]


@pytest.mark.parametrize(
    ("backend", "missing", "error", "match"),
    [
        pytest.param("other", None, ValueError, "unknown backend 'other'", id="unknown"),
        pytest.param("pycocotools", "pycocotools", ModuleNotFoundError, "pip install -U pycocotools", id="pycocotools"),
        pytest.param("ultrafast", "ultrafast_pycocotools", ModuleNotFoundError, "sahi\\[ultrafast\\]", id="ultrafast"),
    ],
)
def test_evaluate_needs_a_known_installed_backend(
    monkeypatch: pytest.MonkeyPatch, backend: Any, missing: str | None, error: type[Exception], match: str
) -> None:
    import sys

    if missing is not None:
        monkeypatch.setitem(sys.modules, missing, None)
        monkeypatch.setitem(sys.modules, f"{missing}.coco", None)
    with pytest.raises(error, match=match):
        evaluate(str(DATA / "dataset.json"), str(DATA / "result.json"), backend=backend)
