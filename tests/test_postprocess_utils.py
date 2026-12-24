"""Tests for the helpers in sahi.postprocess.utils."""

from typing import Any

import numpy as np
import pytest
import torch
from shapely.geometry import MultiPolygon, Polygon

from sahi.postprocess.utils import (
    ObjectPredictionList,
    calculate_box_union,
    coco_segmentation_to_shapely,
    get_merged_mask,
    has_match,
    merge_object_prediction_pair,
    object_prediction_list_to_numpy,
    object_prediction_list_to_torch,
    repair_multipolygon,
    repair_polygon,
)
from sahi.prediction import ObjectPrediction


def square(x: float, y: float, size: float) -> Polygon:
    return Polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])


def prediction(bbox: list[int], score: float, category_id: int = 0, mask: bool = False) -> ObjectPrediction:
    x1, y1, x2, y2 = bbox
    geometry: dict[str, Any] = {"segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]]} if mask else {"bbox": bbox}
    return ObjectPrediction(**geometry, score=score, category_id=category_id, full_shape=[100, 100])


def test_object_prediction_list() -> None:
    """Indexing by int, list, tuple and tensors, assignment, and conversion."""
    preds = [prediction([0, 0, 10, 10], 0.9), prediction([5, 5, 20, 20], 0.5, 1), prediction([1, 1, 2, 2], 0.1)]
    opl = ObjectPredictionList(list(preds))
    assert len(opl) == 3
    assert str(opl) == str(preds)
    assert opl[0].tolist() is preds[0]
    for index in ([0, 2], (0, 2), np.array([0, 2]), torch.tensor([0, 2])):
        assert opl[index].tolist() == [preds[0], preds[2]]
    assert opl[torch.tensor(1)].tolist() is preds[1]
    with pytest.raises(NotImplementedError):
        _ = opl["0"]

    opl[0] = preds[1]
    opl[[1, 2]] = ObjectPredictionList([preds[2], preds[0]])
    assert opl.list == [preds[1], preds[2], preds[0]]
    opl[np.array([0, 1])] = [preds[0], preds[1]]
    assert opl.list == [preds[0], preds[1], preds[0]]
    with pytest.raises(ValueError, match="Single index"):
        opl[0] = [preds[0]]
    with pytest.raises(ValueError, match="multiple indices"):
        opl[[0, 1]] = preds[0]
    with pytest.raises(ValueError):
        opl[[0, 1]] = [preds[0]]
    with pytest.raises(NotImplementedError):
        opl["0"] = preds[0]

    opl.extend(ObjectPredictionList([preds[2]]))
    assert len(opl) == 4
    expected = [[0, 0, 10, 10, 0.9, 0], [5, 5, 20, 20, 0.5, 1], [0, 0, 10, 10, 0.9, 0], [1, 1, 2, 2, 0.1, 0]]
    np.testing.assert_allclose(opl.tonumpy(), expected)
    np.testing.assert_allclose(opl.totensor().numpy(), expected)  # ty: ignore[missing-attribute]
    assert object_prediction_list_to_numpy([]).shape == (0, 6)
    assert tuple(object_prediction_list_to_torch(preds).shape) == (3, 6)  # ty: ignore[missing-attribute]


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
    assert calculate_box_union([0, 0, 1, 1], np.array([2, 2, 3, 3])) == [0, 0, 3, 3]

    if mask:
        # a mask that is empty after buffer(0) is rebuilt from the raw polygons
        line = ObjectPrediction(segmentation=[[0, 0, 5, 0, 5, 0, 0, 0]], score=0.1, category_id=1, full_shape=[99, 99])
        for pair in ((line, high), (high, line)):
            assert merge_object_prediction_pair(*pair).bbox.to_xyxy() == [5, 5, 20, 15]
    else:
        with pytest.raises(ValueError, match="must have masks"):
            get_merged_mask(low, high)


def test_repair_polygons() -> None:
    """Invalid polygons are repaired with buffer(0) and valid ones are returned as they are."""
    valid = square(0, 0, 2)
    assert repair_polygon(valid) is valid
    assert repair_multipolygon(MultiPolygon([valid])).equals(MultiPolygon([valid]))

    bowtie = Polygon([(0, 0), (4, 4), (4, 0), (0, 4)])
    assert repair_polygon(bowtie).is_valid
    # a ring touching itself splits in two, and the larger part is kept
    figure_eight = Polygon([(0, 0), (3, 0), (3, 3), (6, 3), (6, 5), (3, 5), (3, 3), (0, 3)])
    assert repair_polygon(figure_eight).area == 9

    overlapping = MultiPolygon([square(0, 0, 2), square(1, 1, 2)])
    assert len(repair_multipolygon(overlapping).geoms) == 1
    two_groups = MultiPolygon([square(0, 0, 2), square(1, 1, 2), square(10, 10, 2), square(11, 11, 2)])
    assert len(repair_multipolygon(two_groups).geoms) == 2


@pytest.mark.parametrize(
    ("segmentation", "area"),
    [
        pytest.param([0, 0, 4, 0, 4, 4, 0, 4], 16, id="flat-list"),
        pytest.param([[0, 0, 4, 0, 4, 4, 0, 4], [10, 10, 12, 10, 12, 12, 10, 12]], 20, id="nested-list"),
        pytest.param([[0, 0, 4, 4, 4, 0, 0, 4]], 4, id="bowtie"),
    ],
)
def test_coco_segmentation_to_shapely(segmentation: list, area: float) -> None:
    multipolygon = coco_segmentation_to_shapely(segmentation)
    assert multipolygon.is_valid
    assert multipolygon.area == area


def test_coco_segmentation_to_shapely_rejects_mixed_lists() -> None:
    with pytest.raises(ValueError, match="List or List"):
        coco_segmentation_to_shapely([[0, 0, 1, 0, 1, 1], 5])
