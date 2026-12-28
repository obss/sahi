"""Tests for HuggingFace segmentation model integration.

One parametrized suite covers MaskFormer, Mask2Former, and OneFormer across the
instance, semantic, and panoptic heads. Each head is chosen by post-processing,
so a single checkpoint per architecture serves all three heads.
"""

from importlib.util import find_spec

import pytest

from sahi.auto_model import AutoDetectionModel
from sahi.models.huggingface_segmentation import HuggingfaceSegmentationModel, SegmentationType
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.prediction import ObjectPrediction
from sahi.utils.cv import read_image
from tests.utils.huggingface import HuggingfaceConstants as C

pytestmark = [
    pytest.mark.huggingface,
    pytest.mark.skipif(find_spec("transformers") is None, reason="transformers not installed"),
]

DEVICE = "cpu"
CONFIDENCE_THRESHOLD = 0.5
# small inputs keep these CPU runs short, test_get_prediction_detects_cars keeps the default size
IMAGE_SIZE = 320
IMAGE_PATH = "tests/data/small-vehicles1.jpeg"
IMAGE = read_image(IMAGE_PATH)
IMAGE_H, IMAGE_W = IMAGE.shape[:2]

INSTANCE = SegmentationType.INSTANCE_SEGMENTATION


MODELS = {
    "mask2former": C.MASK2FORMER_INSTANCE_MODEL_PATH,
    "maskformer": C.MASKFORMER_MODEL_PATH,
    "oneformer": C.ONEFORMER_MODEL_PATH,
}


# keep the tests of one model on one xdist worker so it loads once
@pytest.fixture(scope="module", params=[pytest.param(m, marks=pytest.mark.xdist_group(m)) for m in MODELS])
def model(request: pytest.FixtureRequest) -> HuggingfaceSegmentationModel:
    return HuggingfaceSegmentationModel(
        model_path=MODELS[request.param],
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        image_size=IMAGE_SIZE,
    )


def assert_valid_segments(object_prediction_list: list[ObjectPrediction]) -> None:
    assert object_prediction_list
    for prediction in object_prediction_list:
        assert isinstance(prediction, ObjectPrediction)
        assert prediction.score.value >= CONFIDENCE_THRESHOLD
        assert prediction.mask is not None
        assert prediction.mask.segmentation


@pytest.mark.parametrize("segmentation_type", SegmentationType, ids=lambda kind: kind.value)
def test_get_sliced_prediction(model: HuggingfaceSegmentationModel, segmentation_type: SegmentationType) -> None:
    model.segmentation_type = segmentation_type
    result = get_sliced_prediction(
        image=IMAGE_PATH,
        detection_model=model,
        slice_height=IMAGE_H,
        slice_width=int(IMAGE_W / 1.5),
        perform_standard_pred=False,
        batch_size=2,
    )
    assert_valid_segments(result.object_prediction_list)


def test_set_model() -> None:
    from transformers import AutoModelForUniversalSegmentation, AutoProcessor

    model = AutoModelForUniversalSegmentation.from_pretrained(C.MASK2FORMER_INSTANCE_MODEL_PATH)
    processor = AutoProcessor.from_pretrained(C.MASK2FORMER_INSTANCE_MODEL_PATH)
    seg_model = HuggingfaceSegmentationModel(
        model=model,
        processor=processor,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        category_mapping={"2": "vehicle"},
        segmentation_type=INSTANCE,
    )
    assert seg_model.model is not None
    # the given name replaces the one of the model, the other classes keep theirs
    assert seg_model.category_mapping == {**model.config.id2label, 2: "vehicle"}


def test_get_prediction_detects_cars() -> None:
    """Accuracy check on a known instance checkpoint via AutoDetectionModel."""
    model = AutoDetectionModel.from_pretrained(
        model_type="huggingface_segmentation",
        model_path=C.MASK2FORMER_INSTANCE_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        segmentation_type=INSTANCE,
    )
    assert isinstance(model, HuggingfaceSegmentationModel)

    result = get_prediction(image=IMAGE, detection_model=model, shift_amount=[0, 0], full_shape=None, postprocess=None)
    assert_valid_segments(result.object_prediction_list)
    car_segments = sum(p.category.name == "car" for p in result.object_prediction_list)
    assert car_segments >= 5


def test_panoptic_conversion_keeps_images_without_segments() -> None:
    """An image with no segments still gets an entry so batch outputs stay paired with their images."""
    import torch

    from sahi.models.huggingface_segmentation import _convert_panoptic_to_binary_masks

    segmentation = torch.zeros((4, 4), dtype=torch.int32)
    segmentation[1:3, 1:3] = 1
    outputs = _convert_panoptic_to_binary_masks(
        [
            {"segmentation": None, "segments_info": []},
            {"segmentation": segmentation, "segments_info": [{"id": 1, "label_id": 2, "score": 0.9}]},
        ]
    )

    assert len(outputs) == 2
    assert outputs[0] == {"segmentation": [], "segments_info": []}
    assert outputs[1]["segments_info"] == [{"id": 1, "label_id": 2, "score": 0.9}]
    assert int(outputs[1]["segmentation"][0].sum()) == 4
