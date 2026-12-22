"""Tests for the SAM 3 model wrapper."""

from types import SimpleNamespace

import numpy as np
import pytest

from sahi.models.sam3 import SAM3DetectionModel
from sahi.predict import get_prediction


def test_category_names_are_the_text_prompts() -> None:
    """The names go to SAM 3 as prompts and name the masks that come back."""
    torch = pytest.importorskip("torch")
    results = pytest.importorskip("ultralytics.engine.results")

    class FakePredictor:
        args = SimpleNamespace(conf=None)

        def __call__(self, image: np.ndarray, text: list[str]) -> list:
            masks = torch.zeros(1, 16, 16)
            masks[0, 2:6, 2:6] = 1
            boxes = torch.tensor([[2, 2, 6, 6, 0.9, text.index("person")]])
            return [results.Results(image, path="", names=dict(enumerate(text)), boxes=boxes, masks=masks)]

    model = SAM3DetectionModel(
        model=FakePredictor(), category_mapping={"1": "car", "2": "person"}, confidence_threshold=0.4, device="cpu"
    )
    (prediction,) = get_prediction(np.zeros((16, 16, 3), dtype=np.uint8), model).object_prediction_list

    assert model.model.args.conf == 0.4
    assert prediction.category.name == "person"
    assert prediction.mask is not None
    assert prediction.mask.bool_mask.sum() == 16
