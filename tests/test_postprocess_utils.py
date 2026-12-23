"""Tests for postprocessing utilities."""

import numpy as np

from sahi.postprocess.utils import ObjectPredictionList, merge_object_prediction_pair
from sahi.prediction import ObjectPrediction
from sahi.utils.cv import get_coco_segmentation_from_bool_mask


class TestPostprocessUtils:
    """Test postprocessing utility functions."""

    def setup_method(self) -> None:
        """Initialize test fixtures."""
        self.test_input = [ObjectPredictionList([1, 2, 3, 4])]

    def test_get_item_int(self) -> None:
        """Test getting item by integer index."""
        obj = self.test_input[0]
        assert obj[0].tolist() == 1

    def test_len(self) -> None:
        """Test length of ObjectPredictionList."""
        obj = self.test_input[0]
        assert len(obj) == 4

    def test_extend(self) -> None:
        """Test extending ObjectPredictionList."""
        import torch

        obj = self.test_input[0]
        obj.extend(ObjectPredictionList([torch.randn(1, 2, 3, 4)]))
        assert len(obj) == 5

    def test_tostring(self) -> None:
        """Test string representation of ObjectPredictionList."""
        obj = self.test_input[0]
        assert str(obj) == str([1, 2, 3, 4])

    def test_merge_object_prediction_pair_keeps_mask_holes(self) -> None:
        """Test that merging the two halves of a ring, as seen in two slices, does not fill its hole."""
        ring = np.zeros((40, 60), dtype=bool)
        ring[5:35, 5:55] = True
        ring[15:25, 20:40] = False
        halves = [ring.copy(), ring.copy()]
        halves[0][:, 35:] = False
        halves[1][:, :25] = False
        predictions = [
            ObjectPrediction(
                segmentation=get_coco_segmentation_from_bool_mask(half), category_id=0, score=0.9, full_shape=[40, 60]
            )
            for half in halves
        ]

        merged = merge_object_prediction_pair(*predictions)

        assert merged.mask is not None
        np.testing.assert_array_equal(merged.mask.bool_mask, ring)
        assert merged.bbox.to_xyxy() == [5, 5, 55, 35]
