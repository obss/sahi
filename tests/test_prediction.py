"""Tests for prediction module."""

import numpy as np

from sahi.predict import agg_prediction
from sahi.prediction import ObjectPrediction, PredictionResult, PredictionScore


class TestPrediction:
    """Test cases for prediction functionality."""

    def test_prediction_score(self) -> None:
        """Test PredictionScore value and comparison operations."""
        prediction_score = PredictionScore(np.array(0.6))
        assert isinstance(prediction_score.value, float)
        assert prediction_score.is_greater_than_threshold(0.5)
        assert not prediction_score.is_greater_than_threshold(0.7)

    def test_agg_prediction_orders_every_prediction(self) -> None:
        """Every prediction gets its reading order index, the last one included."""
        # two words on the first row (given right to left) and one word on the second row
        boxes = [[60, 10, 80, 30], [10, 12, 30, 32], [10, 60, 30, 80]]
        object_prediction_list = [
            ObjectPrediction(bbox=box, category_id=0, category_name="word", score=0.9) for box in boxes
        ]
        result = PredictionResult(
            object_prediction_list=object_prediction_list, image=np.zeros((100, 100, 3), dtype=np.uint8)
        )

        annotations = agg_prediction(result, thresh=5)

        assert [annotation["bbox"] for annotation in annotations] == [
            [60, 10, 20, 20],
            [10, 12, 20, 20],
            [10, 60, 20, 20],
        ]
        assert [annotation["image_id"] for annotation in annotations] == [1, 0, 2]

        single = PredictionResult(
            object_prediction_list=object_prediction_list[:1], image=np.zeros((100, 100, 3), dtype=np.uint8)
        )
        assert [annotation["image_id"] for annotation in agg_prediction(single, thresh=5)] == [0]
