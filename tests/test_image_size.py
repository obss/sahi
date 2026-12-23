"""Every model type can predict at another input size after loading, and gets its own size back."""

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sahi.auto_model import MODEL_TYPE_TO_MODEL_CLASS_NAME
from sahi.models.base import DetectionModel
from sahi.models.huggingface import HuggingfaceDetectionModel
from sahi.models.huggingface_segmentation import HuggingfaceSegmentationModel
from sahi.models.roboflow import RoboflowDetectionModel
from sahi.models.sam3 import SAM3DetectionModel
from sahi.models.torchvision import TorchVisionDetectionModel
from sahi.models.ultralytics import UltralyticsDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.utils.file import import_model_class

SQUARE = {"height": 1920, "width": 1920}


def model_of(model_class: type[DetectionModel], **attributes: Any) -> DetectionModel:
    """Create a model without loading weights or checking packages."""
    model = model_class.__new__(model_class)
    vars(model).update({"image_size": None, "model_path": "model", **attributes})
    return model


@pytest.mark.parametrize("model_type", MODEL_TYPE_TO_MODEL_CLASS_NAME)
def test_every_model_type_is_supported(model_type: str) -> None:
    try:
        model_class = import_model_class(model_type, MODEL_TYPE_TO_MODEL_CLASS_NAME[model_type])
    except ImportError as error:
        pytest.skip(str(error))
    assert issubclass(model_class, DetectionModel)
    assert model_class._image_size_attributes is not DetectionModel._image_size_attributes


@pytest.mark.parametrize(
    ("model_class", "holder", "name", "before", "expected"),
    [
        (SAM3DetectionModel, "model.args", "imgsz", 1008, 1920),
        (HuggingfaceDetectionModel, "_processor", "size", {"height": 640, "width": 640}, SQUARE),
        (
            HuggingfaceDetectionModel,
            "_processor.image_processor",
            "size",
            {"shortest_edge": 800, "longest_edge": 1333},
            {"shortest_edge": 1920, "longest_edge": sys.maxsize},
        ),
        (HuggingfaceSegmentationModel, "_processor", "size", {"shortest_edge": 800, "longest_edge": 1333}, SQUARE),
    ],
)
def test_size_is_changed_and_restored(
    model_class: type[DetectionModel], holder: str, name: str, before: Any, expected: Any
) -> None:
    target = value = SimpleNamespace(**{name: before, "do_resize": False})
    attribute, *inner = holder.split(".")
    for part in reversed(inner):
        value = SimpleNamespace(**{part: value})
    model = model_of(model_class, **{attribute: value})

    with model.use_image_size(1920):
        assert getattr(target, name) == expected
    assert getattr(target, name) == before


def test_torchvision_gets_its_default_size_back() -> None:
    """Without image_size the sizes of the transform are used, and a prediction at another size replaces them."""
    transform = SimpleNamespace(min_size=(800,), max_size=1333)
    model = model_of(TorchVisionDetectionModel, model=SimpleNamespace(transform=transform))
    with model.use_image_size(1920):
        assert model.image_size == 1920
        transform.min_size, transform.max_size = (1080,), 1920
    assert (model.image_size, transform.min_size, transform.max_size) == (None, (800,), 1333)


@pytest.mark.parametrize(
    "model",
    [
        model_of(RoboflowDetectionModel, _use_universe=True),
        model_of(
            UltralyticsDetectionModel,
            model=SimpleNamespace(predictor=SimpleNamespace(model=SimpleNamespace(format="onnx", dynamic=False))),
        ),
    ],
)
def test_fixed_size_is_an_error(model: DetectionModel) -> None:
    with pytest.raises(ValueError, match="fixed input size"):
        get_sliced_prediction(np.zeros((640, 640, 3), np.uint8), model, 320, 320, standard_pred_image_size=640)
