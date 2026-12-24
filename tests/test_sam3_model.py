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
        model=FakePredictor(),
        category_mapping={"1": "car", "2": "person"},
        confidence_threshold=0.4,
        image_size=320,
        device="cpu",
    )
    (prediction,) = get_prediction(np.zeros((16, 16, 3), dtype=np.uint8), model).object_prediction_list

    assert (model.model.args.conf, model.model.args.imgsz) == (0.4, 320)
    assert prediction.category.name == "person"
    assert prediction.mask is not None
    assert prediction.mask.bool_mask.sum() == 16


@pytest.mark.parametrize(("image_size", "imgsz"), [(None, 1008), (640, 640)], ids=["default-size", "image-size"])
def test_load_model_creates_the_predictor(image_size: int | None, imgsz: int) -> None:
    """The predictor is created without reading weights, at the SAM 3 input size unless image_size is set."""
    pytest.importorskip("ultralytics.models.sam")

    model = SAM3DetectionModel(
        model_path="weights/sam3.pt", category_mapping={"5": "car"}, image_size=image_size, device="cpu"
    )
    assert (model.model.args.model, model.model.args.imgsz) == ("weights/sam3.pt", imgsz)
    assert model.category_mapping == {"0": "car"}
    assert (model.has_mask, model.is_obb) == (True, False)


def test_rejects_missing_prompts_or_model() -> None:
    with pytest.raises(ValueError, match="needs text prompts"):
        SAM3DetectionModel(model=SimpleNamespace(), device="cpu")
    model = SAM3DetectionModel(category_mapping={"0": "car"}, device="cpu", load_at_init=False)
    with pytest.raises(ValueError, match="Model is not loaded"):
        model.perform_inference(np.zeros((8, 8, 3), dtype=np.uint8))
