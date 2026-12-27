"""Tests for the helpers in sahi.postprocess.utils."""

from typing import Any

import numpy as np
import pytest
import torch

from sahi.postprocess import utils as postprocess_utils
from sahi.postprocess.utils import (
    ObjectPredictionList,
    calculate_box_union,
    get_merged_mask,
    has_match,
    merge_object_prediction_pair,
    object_prediction_list_to_numpy,
    object_prediction_list_to_torch,
)
from sahi.prediction import ObjectPrediction
from sahi.utils.polygon import polygon_areas


def prediction(bbox: list[int], score: float, category_id: int = 0, mask: bool = False) -> ObjectPrediction:
    x1, y1, x2, y2 = bbox
    geometry: dict[str, Any] = {"segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]]} if mask else {"bbox": bbox}
    return ObjectPrediction(**geometry, score=score, category_id=category_id, full_shape=[100, 100])


PREDS = [prediction([0, 0, 10, 10], 0.9), prediction([5, 5, 20, 20], 0.5, 1), prediction([1, 1, 2, 2], 0.1)]


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        pytest.param(0, PREDS[0], id="int"),
        pytest.param(torch.tensor(1), PREDS[1], id="scalar-tensor"),
        pytest.param([0, 2], [PREDS[0], PREDS[2]], id="list"),
        pytest.param((0, 2), [PREDS[0], PREDS[2]], id="tuple"),
        pytest.param(np.array([0, 2]), [PREDS[0], PREDS[2]], id="array"),
        pytest.param(torch.tensor([0, 2]), [PREDS[0], PREDS[2]], id="tensor"),
    ],
)
def test_object_prediction_list_getitem(index: Any, expected: Any) -> None:
    assert ObjectPredictionList(list(PREDS))[index].tolist() == expected


@pytest.mark.parametrize(
    ("index", "value", "expected"),
    [
        pytest.param(0, PREDS[1], [PREDS[1], PREDS[1], PREDS[2]], id="int"),
        pytest.param(
            [1, 2], ObjectPredictionList([PREDS[2], PREDS[0]]), [PREDS[0], PREDS[2], PREDS[0]], id="list-of-opl"
        ),
        pytest.param(np.array([0, 1]), [PREDS[2], PREDS[2]], [PREDS[2], PREDS[2], PREDS[2]], id="array-of-list"),
    ],
)
def test_object_prediction_list_setitem(index: Any, value: Any, expected: list) -> None:
    opl = ObjectPredictionList(list(PREDS))
    opl[index] = value
    assert opl.list == expected


@pytest.mark.parametrize(
    ("index", "value", "error", "match"),
    [
        pytest.param("0", None, NotImplementedError, None, id="get-str"),
        pytest.param("0", PREDS[0], NotImplementedError, None, id="set-str"),
        pytest.param(0, [PREDS[0]], ValueError, "Single index", id="list-for-int"),
        pytest.param([0, 1], PREDS[0], ValueError, "multiple indices", id="one-for-list"),
        pytest.param([0, 1], [PREDS[0]], ValueError, None, id="length-mismatch"),
    ],
)
def test_object_prediction_list_rejects_invalid_index(
    index: Any, value: Any, error: type[Exception], match: str | None
) -> None:
    opl = ObjectPredictionList(list(PREDS))
    with pytest.raises(error, match=match):
        if value is None:
            _ = opl[index]
        else:
            opl[index] = value


def test_object_prediction_list_conversion() -> None:
    """len, str, extend, and the numpy and torch arrays of box, score and category."""
    opl = ObjectPredictionList(list(PREDS))
    assert len(opl) == 3
    assert str(opl) == str(PREDS)
    opl.extend(ObjectPredictionList([PREDS[0]]))
    assert len(opl) == 4
    expected = [[0, 0, 10, 10, 0.9, 0], [5, 5, 20, 20, 0.5, 1], [1, 1, 2, 2, 0.1, 0], [0, 0, 10, 10, 0.9, 0]]
    np.testing.assert_allclose(opl.tonumpy(), expected)
    np.testing.assert_allclose(opl.totensor().numpy(), expected)  # ty: ignore[missing-attribute]
    assert object_prediction_list_to_numpy([]).shape == (0, 6)
    assert tuple(object_prediction_list_to_torch(PREDS).shape) == (3, 6)  # ty: ignore[missing-attribute]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(postprocess_utils, "is_available", lambda name: False)
        with pytest.raises(ImportError, match="torch is required"):
            object_prediction_list_to_torch(PREDS)


@pytest.mark.parametrize(
    ("first", "second", "area", "intersection"),
    [
        pytest.param(np.array([0, 0, 10, 10], np.uint8), np.array([20, 0, 30, 10], np.uint8), 100, 0, id="apart"),
        pytest.param(
            np.array([0, 0, 512, 512], np.uint16), np.array([0, 0, 256, 512], np.uint16), 262144, 131072, id="large"
        ),
        pytest.param(np.array([0, 0, 8.5, 2], np.float16), np.array([8, 0, 9, 2], np.float16), 17, 1, id="fractional"),
    ],
)
def test_box_areas(first: np.ndarray, second: np.ndarray, area: float, intersection: float) -> None:
    assert postprocess_utils.calculate_area(first) == area
    assert postprocess_utils.calculate_intersection_area(first, second) == intersection


@pytest.mark.parametrize(
    ("box2", "metric", "threshold", "expected"),
    [
        pytest.param([0, 0, 10, 10], "IOU", 1.0, True, id="identical"),
        pytest.param([0, 0, 10, 5], "IOU", 0.5, True, id="iou-half"),
        pytest.param([0, 0, 10, 5], "IOU", 0.51, False, id="iou-below"),
        pytest.param([2, 2, 4, 4], "IOU", 0.5, False, id="inside-iou"),
        pytest.param([2, 2, 4, 4], "IOS", 1.0, True, id="inside-ios"),
        pytest.param([20, 20, 30, 30], "IOS", 0.0, True, id="apart-zero-threshold"),
        pytest.param([20, 20, 30, 30], "IOS", 0.01, False, id="apart"),
        pytest.param([5, 5, 5, 5], "IOU", 0.01, False, id="zero-area-iou"),
        pytest.param([5, 5, 5, 5], "IOS", 0.01, False, id="zero-area-ios"),
    ],
)
def test_has_match(box2: list[int], metric: str, threshold: float, expected: bool) -> None:
    assert has_match(prediction([0, 0, 10, 10], 0.9), prediction(box2, 0.5), metric, threshold) == expected


def test_has_match_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError):
        has_match(prediction([0, 0, 1, 1], 0.9), prediction([0, 0, 1, 1], 0.9), "DICE")


@pytest.mark.parametrize("mask", [False, True], ids=["bbox", "mask"])
def test_merge_object_prediction_pair(mask: bool) -> None:
    """The merged prediction has the box union, the higher score and its category."""
    low, high = prediction([0, 0, 10, 10], 0.4, 1, mask), prediction([5, 5, 20, 15], 0.8, 2, mask)
    for pair in ((low, high), (high, low)):
        merged = merge_object_prediction_pair(*pair)
        assert merged.bbox.to_xyxy() == [0, 0, 20, 15]
        assert merged.score.value == 0.8
        assert merged.category.id == 2
        assert (merged.mask is not None) == mask


def test_merge_edge_cases() -> None:
    assert calculate_box_union([0, 0, 1, 1], np.array([2, 2, 3, 3])) == [0, 0, 3, 3]
    with pytest.raises(ValueError, match="must have masks"):
        get_merged_mask(prediction([0, 0, 10, 10], 0.4), prediction([5, 5, 20, 15], 0.8))
    # a mask that is only a line adds nothing
    high = prediction([5, 5, 20, 15], 0.8, 2, mask=True)
    line = ObjectPrediction(segmentation=[[0, 0, 5, 0, 5, 0, 0, 0]], score=0.1, category_id=1, full_shape=[99, 99])
    for pair in ((line, high), (high, line)):
        assert merge_object_prediction_pair(*pair).bbox.to_xyxy() == [5, 5, 20, 15]
    # masks that don't touch merge into one mask with two parts
    far = prediction([50, 50, 60, 60], 0.3, 2, mask=True)
    merged = merge_object_prediction_pair(high, far)
    assert merged.bbox.to_xyxy() == [5, 5, 60, 60]
    assert merged.mask is not None
    assert len(merged.mask.segmentation) == 2


@pytest.mark.parametrize(
    ("segmentation1", "segmentation2", "area", "parts"),
    [
        pytest.param([[0, 0, 4, 0, 4, 4, 0, 4]], [[2, 2, 6, 2, 6, 6, 2, 6]], 28, 1, id="overlap"),
        pytest.param([[0, 0, 4, 0, 4, 4, 0, 4]], [[4, 0, 8, 0, 8, 4, 4, 4]], 32, 1, id="shared-side"),
        pytest.param(
            [[0, 0, 9, 0, 9, 9, 0, 9], [3, 3, 6, 3, 6, 6, 3, 6]], [[8, 8, 10, 8, 10, 10, 8, 10]], 75, 2, id="hole"
        ),
        pytest.param([[0, 0, 0.2, 0, 0.2, 0.2]], [[0.1, 0, 0.3, 0, 0.3, 0.2]], 0, 2, id="thinner-than-a-pixel"),
    ],
)
def test_get_merged_mask(segmentation1: list, segmentation2: list, area: float, parts: int) -> None:
    """The merged mask covers the pixels of both masks."""
    masks = [
        ObjectPrediction(segmentation=segmentation, score=0.5, category_id=1, full_shape=[50, 50])
        for segmentation in (segmentation1, segmentation2)
    ]
    merged = get_merged_mask(*masks).segmentation
    assert len(merged) == parts
    if area:
        assert polygon_areas([merged]) == pytest.approx([area])
