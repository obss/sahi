"""Tests for HuggingFace segmentation model integration.

One parametrized suite covers MaskFormer, Mask2Former, and OneFormer across the
instance, semantic, and panoptic heads. Each head is chosen by post-processing,
so a single checkpoint per architecture serves all three heads.
"""

from collections.abc import Iterator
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
SEMANTIC = SegmentationType.SEMANTIC_SEGMENTATION
PANOPTIC = SegmentationType.PANOPTIC_SEGMENTATION


def case(model_path: str, segmentation_type: SegmentationType, case_id: str) -> object:
    # keep the tests of one case on one xdist worker so the model loads once
    return pytest.param((model_path, segmentation_type), id=case_id, marks=pytest.mark.xdist_group(case_id))


CASES = [
    case(C.MASK2FORMER_INSTANCE_MODEL_PATH, INSTANCE, "mask2former-instance"),
    case(C.MASK2FORMER_INSTANCE_MODEL_PATH, SEMANTIC, "mask2former-semantic"),
    case(C.MASK2FORMER_INSTANCE_MODEL_PATH, PANOPTIC, "mask2former-panoptic"),
    case(C.MASKFORMER_MODEL_PATH, INSTANCE, "maskformer-instance"),
    case(C.MASKFORMER_MODEL_PATH, SEMANTIC, "maskformer-semantic"),
    case(C.MASKFORMER_MODEL_PATH, PANOPTIC, "maskformer-panoptic"),
    case(C.ONEFORMER_MODEL_PATH, INSTANCE, "oneformer-instance"),
    case(C.ONEFORMER_MODEL_PATH, SEMANTIC, "oneformer-semantic"),
    case(C.ONEFORMER_MODEL_PATH, PANOPTIC, "oneformer-panoptic"),
]


@pytest.fixture(scope="module", params=CASES)
def model(request: pytest.FixtureRequest) -> Iterator[HuggingfaceSegmentationModel]:
    model_path, segmentation_type = request.param
    yield HuggingfaceSegmentationModel(
        model_path=model_path,
        segmentation_type=segmentation_type,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=DEVICE,
        image_size=IMAGE_SIZE,
        load_at_init=True,
    )


def assert_valid_segments(object_prediction_list: list[ObjectPrediction]) -> None:
    assert object_prediction_list
    for prediction in object_prediction_list:
        assert isinstance(prediction, ObjectPrediction)
        assert prediction.score.value >= CONFIDENCE_THRESHOLD
        assert prediction.mask is not None
        assert prediction.mask.segmentation


def test_load_model(model: HuggingfaceSegmentationModel) -> None:
    assert model.model is not None


def test_convert_original_predictions(model: HuggingfaceSegmentationModel) -> None:
    model.perform_inference(IMAGE)
    assert model.original_predictions is not None

    model.convert_original_predictions()
    assert_valid_segments(model.object_prediction_list)


def test_get_sliced_prediction(model: HuggingfaceSegmentationModel) -> None:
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
        segmentation_type=INSTANCE,
    )
    assert seg_model.model is not None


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
