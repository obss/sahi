"""Tests for PredictionScore and PredictionResult."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sahi.prediction import ObjectPrediction, PredictionResult, PredictionScore


def test_prediction_score() -> None:
    """A numpy score becomes a float and compares with plain numbers."""
    prediction_score = PredictionScore(np.array(0.6))
    assert isinstance(prediction_score.value, float)
    assert prediction_score.is_greater_than_threshold(0.5)
    assert not prediction_score.is_greater_than_threshold(0.7)
    assert prediction_score == 0.6
    assert 0.5 < prediction_score < 0.7
    assert not prediction_score > 0.7
    assert not prediction_score < 0.5
    assert repr(prediction_score) == "PredictionScore: <value: 0.6>"
    assert prediction_score != "0.6"
    for compare in (
        prediction_score.__gt__,
        prediction_score.__ge__,
        prediction_score.__lt__,
        prediction_score.__le__,
    ):
        assert compare("0.6") is NotImplemented


def test_prediction_score_inclusive_comparisons() -> None:
    """A score compares with >= and <= as it does with > and <."""
    prediction_score = PredictionScore(0.6)
    assert prediction_score >= 0.6
    assert prediction_score <= 0.6
    assert 0.6 <= prediction_score <= 0.6
    assert not prediction_score >= 0.7
    assert not prediction_score <= 0.5


def test_prediction_score_compares_with_another_score() -> None:
    """Two scores compare by value, so predictions can be sorted by score."""
    low, high = PredictionScore(0.4), PredictionScore(np.float32(0.9))
    assert high > low
    assert low < high
    assert high >= low
    assert low <= high
    assert low == PredictionScore(0.4)
    assert low != high
    assert max(low, high) is high
    predictions = [
        ObjectPrediction(bbox=[0, 0, 10, 10], category_id=0, category_name="car", score=score)
        for score in (0.4, 0.9, 0.1)
    ]
    ordered = sorted(predictions, key=lambda prediction: prediction.score, reverse=True)
    assert [prediction.score.value for prediction in ordered] == [0.9, 0.4, 0.1]


@pytest.mark.parametrize("image_type", ["path", "array", "pil"])
def test_prediction_result_exports(image_type: str, tmp_path: Path) -> None:
    """A result reads the image size from any source and exports to COCO, FiftyOne and a visual."""
    array = np.zeros((20, 30, 3), dtype=np.uint8)
    image_path = tmp_path / "image.png"
    Image.fromarray(array).save(image_path)
    image = {"path": str(image_path), "array": array, "pil": Image.fromarray(array)}[image_type]
    predictions = [
        ObjectPrediction(bbox=[3, 2, 9, 12], category_id=1, category_name="car", score=0.9, full_shape=[20, 30]),
        ObjectPrediction(
            segmentation=[[10, 4, 20, 4, 20, 8, 10, 8]],
            category_id=2,
            category_name="cat",
            score=0.4,
            full_shape=[20, 30],
        ),
    ]
    result = PredictionResult(object_prediction_list=predictions, image=image, durations_in_seconds={"x": 1})
    assert (result.image_width, result.image_height) == (30, 20)
    assert result.image.size == (30, 20)

    annotations = result.to_coco_annotations()
    assert [a["bbox"] for a in annotations] == [[3, 2, 6, 10], [10, 4, 10, 4]]
    assert [a["segmentation"] == [] for a in annotations] == [True, False]
    assert [a["image_id"] for a in result.to_coco_predictions(image_id=7)] == [7, 7]

    # nothing to convert needs no imantics
    assert PredictionResult(object_prediction_list=[], image=array).to_imantics_annotations() == []
    if importlib.util.find_spec("imantics") is None:
        with pytest.raises(ImportError, match="imantics"):
            result.to_imantics_annotations()

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "fiftyone", None)
        with pytest.raises(ImportError, match="install -U fiftyone"):
            result.to_fiftyone_detections()
        with pytest.raises(ImportError, match="install -U fiftyone"):
            predictions[0].to_fiftyone_detection(image_height=20, image_width=30)

    pytest.importorskip("fiftyone")
    detections = result.to_fiftyone_detections()
    assert [d.label for d in detections] == ["car", "cat"]
    assert detections[0].bounding_box == pytest.approx([0.1, 0.1, 0.2, 0.5])
    assert detections[0].confidence == 0.9

    result.export_visuals(str(tmp_path / "visuals"), file_name="out", hide_conf=True)
    assert (tmp_path / "visuals" / "out.png").is_file()
