"""Tests for the AutoDetectionModel registry."""

import ast
from pathlib import Path

import pytest

import sahi.models
from sahi.auto_model import MODEL_TYPE_TO_MODEL_CLASS_NAME

MODELS_DIR = Path(sahi.models.__file__).parent


@pytest.mark.parametrize(("model_type", "class_name"), sorted(MODEL_TYPE_TO_MODEL_CLASS_NAME.items()))
def test_model_type_points_at_a_defined_class(model_type: str, class_name: str) -> None:
    """Every registered model type has a module that defines its class, without importing the framework."""
    module_path = MODELS_DIR / f"{model_type}.py"
    assert module_path.is_file(), f"{model_type} has no module at {module_path}"

    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    assert class_name in defined, f"{module_path.name} does not define {class_name}"


def test_detection_model_state(caplog: pytest.LogCaptureFixture) -> None:
    """A model without predictions has none to give, remapping needs a mapping, and unloading drops the model."""
    from sahi.models.base import DetectionModel
    from sahi.prediction import ObjectPrediction

    detection_model = DetectionModel(device="cpu", load_at_init=False)
    assert detection_model._tensor_slice_predictor((32, 32, 3)) is None
    assert detection_model.object_prediction_list == []
    detection_model._object_prediction_list_per_image = []
    assert detection_model.object_prediction_list == []

    with pytest.raises(ValueError, match="category_remapping cannot be None"):
        detection_model._apply_category_remapping()
    detection_model.category_remapping = {"0": 5}
    detection_model._object_prediction_list_per_image = None
    detection_model._apply_category_remapping()
    assert "Unknown type for self._object_prediction_list_per_image" in caplog.text
    prediction = ObjectPrediction(bbox=[0, 0, 2, 2], category_id=0, category_name="car")
    detection_model._object_prediction_list_per_image = [[prediction]]
    detection_model._apply_category_remapping()
    assert (detection_model.object_prediction_list[0].category.id, prediction.category.name) == (5, "car")

    detection_model.model = object()
    detection_model.unload_model()
    assert detection_model.model is None
