"""Tests for Roboflow Universe model integration."""

import importlib.util
import sys

import pytest

from sahi import AutoDetectionModel
from sahi.models.roboflow import RoboflowDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.utils.cv import read_image

pytestmark = [
    pytest.mark.skipif(
        sys.version_info[:2] < (3, 12) or sys.platform in ("darwin", "win32"),
        reason="Requires Python 3.12 or higher, skipped on macOS and Windows",
    ),
    pytest.mark.skipif(
        importlib.util.find_spec("rfdetr") is None,
        reason="roboflow inference pins onnxruntime below the first version with cp314 wheels",
    ),
    pytest.mark.flaky(reruns=3, reruns_delay=2),
    pytest.mark.roboflow,
]


def test_roboflow_universe() -> None:
    """Test the Roboflow Universe model for object detection."""
    model = AutoDetectionModel.from_pretrained(
        model_type="roboflow",
        model="rfdetr-base",
        confidence_threshold=0.5,
        device="cpu",
    )

    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)

    result = get_prediction(image, model)
    predictions = result.object_prediction_list

    assert len(predictions) > 0

    sliced_results = get_sliced_prediction(
        image,
        model,
        slice_height=400,
        slice_width=400,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
    )

    sliced_predictions = sliced_results.object_prediction_list
    assert len(sliced_predictions) > len(predictions)


def test_roboflow_universe_segmentation() -> None:
    """Test the Roboflow Universe model for instance segmentation."""
    model = AutoDetectionModel.from_pretrained(
        model_type="roboflow",
        model="coco-dataset-vdnr1/37",
        confidence_threshold=0.5,
        device="cpu",
    )

    assert isinstance(model, RoboflowDetectionModel)

    assert model.has_mask

    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)

    result = get_prediction(image, model)
    predictions = result.object_prediction_list

    assert len(predictions) > 0
    assert predictions[0].mask

    sliced_results = get_sliced_prediction(
        image,
        model,
        slice_height=224,
        slice_width=224,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
    )

    sliced_predictions = sliced_results.object_prediction_list
    assert len(sliced_predictions) > len(predictions)


def test_rfdetr() -> None:
    """Test an RF-DETR model class for object detection."""
    from rfdetr.assets.coco_classes import COCO_CLASSES
    from rfdetr.detr import RFDETRBase

    model = AutoDetectionModel.from_pretrained(
        model_type="roboflow",
        model=RFDETRBase,
        confidence_threshold=0.5,
        # str keys as in the docs, the segmentation tests pass the int keys of rfdetr
        category_mapping={str(key): name for key, name in COCO_CLASSES.items()},
        device="cpu",
    )

    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)

    result = get_prediction(image, model)
    predictions = result.object_prediction_list

    assert len(predictions) > 0
    assert "car" in {prediction.category.name for prediction in predictions}

    sliced_results = get_sliced_prediction(
        image,
        model,
        slice_height=400,
        slice_width=400,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
    )

    sliced_predictions = sliced_results.object_prediction_list
    assert len(sliced_predictions) > len(predictions)


def test_rfdetr_seg() -> None:
    """Test an RF-DETR model instance for instance segmentation."""
    from rfdetr.assets.coco_classes import COCO_CLASSES
    from rfdetr.detr import RFDETRSegMedium

    model = AutoDetectionModel.from_pretrained(
        model_type="roboflow",
        model=RFDETRSegMedium(),
        confidence_threshold=0.5,
        category_mapping=COCO_CLASSES,
        image_size=432,
        device="cpu",
    )

    assert isinstance(model, RoboflowDetectionModel)

    assert model.has_mask

    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)

    result = get_prediction(image, model)
    predictions = result.object_prediction_list

    assert len(predictions) > 0
    assert predictions[0].mask

    sliced_results = get_sliced_prediction(
        image,
        model,
        slice_height=400,
        slice_width=400,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
    )

    sliced_predictions = sliced_results.object_prediction_list
    assert len(sliced_predictions) > len(predictions)


def test_rfdetr_seg_by_class_name() -> None:
    """An RF-DETR class name string selects a local model instead of Roboflow Universe."""
    from rfdetr.assets.coco_classes import COCO_CLASSES

    model = AutoDetectionModel.from_pretrained(
        model_type="roboflow",
        model="RFDETRSegMedium",
        confidence_threshold=0.5,
        category_mapping=COCO_CLASSES,
        image_size=432,
        device="cpu",
    )

    assert isinstance(model, RoboflowDetectionModel)

    assert model.has_mask

    result = get_prediction(read_image("tests/data/small-vehicles1.jpeg"), model)
    assert len(result.object_prediction_list) > 0


def test_rfdetr_class_name_does_not_use_universe() -> None:
    """Class-name strings must not be routed to the API, plain strings must be."""
    from sahi.models.roboflow import RoboflowDetectionModel

    for name in (
        "RFDETRAtto",
        "RFDETRFemto",
        "RFDETRPico",
        "RFDETRXLarge",
        "RFDETR2XLarge",
        "RFDETRSegMedium",
    ):
        local = RoboflowDetectionModel(model=name, load_at_init=False)
        assert local._use_universe is False

    universe = RoboflowDetectionModel(model="rfdetr-base", load_at_init=False)
    assert universe._use_universe is True


def test_rfdetr_plus_model_missing_does_not_break_local(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing optional rfdetr[plus] classes must not break standard local models."""
    import importlib.machinery
    import types

    from sahi.models.roboflow import RoboflowDetectionModel

    class RFDETRNano:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    fake_detr = types.ModuleType("rfdetr.detr")
    setattr(fake_detr, "RFDETRNano", RFDETRNano)

    class _FakeRfdetr(types.ModuleType):
        def __getattr__(self, name: str) -> object:
            if name in {"RFDETRAtto", "RFDETRFemto", "RFDETRPico", "RFDETRXLarge", "RFDETR2XLarge"}:
                raise ImportError("requires rfdetr[plus]")
            raise AttributeError(name)

    fake_rfdetr = _FakeRfdetr("rfdetr")
    fake_rfdetr.__spec__ = importlib.machinery.ModuleSpec("rfdetr", loader=None)
    setattr(fake_rfdetr, "detr", fake_detr)
    monkeypatch.setitem(sys.modules, "rfdetr", fake_rfdetr)
    monkeypatch.setitem(sys.modules, "rfdetr.detr", fake_detr)

    plus_model = RoboflowDetectionModel(model="RFDETRAtto", load_at_init=False)
    with pytest.raises(ImportError, match=r"rfdetr\[plus\]"):
        plus_model.load_model()

    nano_model = RoboflowDetectionModel(model="RFDETRNano", load_at_init=False)
    nano_model.load_model()
    assert isinstance(nano_model.model, RFDETRNano)


def test_rfdetr_unresolvable_model_raises() -> None:
    """An unusable local model reports how to pass a local RF-DETR model."""
    from sahi.models.roboflow import RoboflowDetectionModel

    detection_model = RoboflowDetectionModel(model=None, load_at_init=False)
    with pytest.raises(ValueError, match="Could not resolve a local RF-DETR model"):
        detection_model.load_model()
