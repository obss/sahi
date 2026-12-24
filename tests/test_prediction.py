"""Tests for prediction module."""

import json

import numpy as np

from sahi.prediction import ObjectPrediction, PredictionResult, PredictionScore


class TestPrediction:
    """Test cases for prediction functionality."""

    def test_prediction_score(self) -> None:
        """Test PredictionScore value and comparison operations."""
        prediction_score = PredictionScore(np.array(0.6))
        assert isinstance(prediction_score.value, float)
        assert prediction_score.is_greater_than_threshold(0.5)
        assert not prediction_score.is_greater_than_threshold(0.7)

    def test_prediction_score_numpy_scalar_is_json_serializable(self) -> None:
        """A numpy scalar score, as torchvision returns, becomes a Python float that json can dump."""
        result = PredictionResult(
            object_prediction_list=[
                ObjectPrediction(bbox=[0, 0, 10, 10], category_id=1, category_name="car", score=np.float32(0.6))
            ],
            image=np.zeros((20, 20, 3), dtype=np.uint8),
        )

        predictions = result.to_coco_predictions(image_id=1)

        assert isinstance(predictions[0]["score"], float)
        assert json.loads(json.dumps(predictions)) == predictions
