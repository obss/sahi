"""Tests for TorchVision detection model integration."""

from pathlib import Path

import numpy as np
import pytest
import torchvision
from torchvision.models.detection.faster_rcnn import RoIHeads
from torchvision.models.detection.ssd import SSDHead

from sahi.constants import COCO_CLASSES
from sahi.models.torchvision import MODEL_NAME_TO_CONSTRUCTOR, TorchVisionDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.prediction import ObjectPrediction
from sahi.utils.cv import read_image

from .utils.torchvision import TorchVisionConstants

MODEL_DEVICE = "cpu"
CONFIDENCE_THRESHOLD = 0.5
IMAGE_SIZE = 320


class TestTorchVisionDetectionModel:
    """Test TorchVision detection model functionality."""

    def test_load_model_without_config_path(self) -> None:
        """Test loading TorchVision model without config path."""
        torchvision_detection_model = TorchVisionDetectionModel(
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
        )
        assert isinstance(torchvision_detection_model.model.roi_heads, RoIHeads)

    def test_set_model(self) -> None:
        """Test setting a pre-loaded TorchVision model."""
        NUM_CLASSES = 15

        model = torchvision.models.detection.ssd300_vgg16(num_classes=NUM_CLASSES, weights=None, weights_backbone=None)
        torchvision_detection_model = TorchVisionDetectionModel(
            model=model,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
        )

        assert isinstance(torchvision_detection_model.model.head, SSDHead)

    def test_perform_inference_without_mask_output(self) -> None:
        """Test inference without mask output."""
        from sahi.models.torchvision import TorchVisionDetectionModel

        # init model
        torchvision_detection_model = TorchVisionDetectionModel(
            config_path=TorchVisionConstants.SSD300_CONFIG_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
            image_size=IMAGE_SIZE,
        )
        # prepare image
        image_path = "tests/data/small-vehicles1.jpeg"
        image = read_image(image_path)

        # perform inference
        torchvision_detection_model.perform_inference(image)
        original_predictions = torchvision_detection_model.original_predictions
        assert original_predictions is not None
        assert isinstance(original_predictions, list)
        assert len(original_predictions) > 0

        boxes = list(original_predictions[0]["boxes"].cpu().detach().numpy())
        scores = list(original_predictions[0]["scores"].cpu().detach().numpy())
        category_ids = list(original_predictions[0]["labels"].cpu().detach().numpy())

        # get image height and width
        image_height, image_width = image.shape[:2]

        # ensure all box coords are valid
        for box_ind in range(len(boxes)):
            assert len(boxes[box_ind]) == 4
            assert boxes[box_ind][0] <= image_width
            assert boxes[box_ind][1] <= image_height
            assert boxes[box_ind][2] <= image_width
            assert boxes[box_ind][3] <= image_height
            for coord_ind in range(len(boxes[box_ind])):
                assert boxes[box_ind][coord_ind] >= 0

        # ensure all category ids are valid
        for category_id_ind in range(len(category_ids)):
            assert category_ids[category_id_ind] < len(COCO_CLASSES)
            assert category_ids[category_id_ind] >= 0

        # ensure all scores are valid
        for score_ind in range(len(scores)):
            assert scores[score_ind] <= 1
            assert scores[score_ind] >= 0

    def test_image_size_sets_longer_side(self) -> None:
        """Test that image_size is the longer side of the model input for a non-square image."""
        import torch

        from sahi.models.torchvision import TorchVisionDetectionModel

        # init model
        torchvision_detection_model = TorchVisionDetectionModel(
            config_path=TorchVisionConstants.FASTERRCNN_CONFIG_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
            image_size=IMAGE_SIZE,
        )

        # prepare image
        image_path = "tests/data/small-vehicles1.jpeg"
        image = read_image(image_path)

        # perform inference
        torchvision_detection_model.perform_inference(image)

        # get the size the model resizes this image to
        image_tensor = torch.zeros(3, image.shape[0], image.shape[1])
        image_list, _ = torchvision_detection_model.model.transform([image_tensor])
        assert image.shape[0] != image.shape[1]
        assert max(image_list.image_sizes[0]) == IMAGE_SIZE

    def test_convert_original_predictions_without_mask_output(self) -> None:
        """Test converting predictions without mask output."""
        torchvision_detection_model = TorchVisionDetectionModel(
            config_path=TorchVisionConstants.FASTERRCNN_CONFIG_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
            image_size=IMAGE_SIZE,
        )

        # prepare image
        image_path = "tests/data/small-vehicles1.jpeg"
        image = read_image(image_path)

        # perform inference
        torchvision_detection_model.perform_inference(image)

        # convert predictions to ObjectPrediction list
        torchvision_detection_model.convert_original_predictions()
        object_prediction_list = torchvision_detection_model.object_prediction_list
        assert isinstance(object_prediction_list, list)
        assert isinstance(object_prediction_list[0], ObjectPrediction)

        # confirm that masks do not exist
        assert object_prediction_list[0].mask is None

        # compare
        assert len(object_prediction_list) == 13
        assert object_prediction_list[0].category.id == 3
        assert object_prediction_list[0].category.name == "car"
        np.testing.assert_almost_equal(
            object_prediction_list[0].bbox.to_xywh(), [320.74, 319.55, 59.17, 46.51], decimal=1
        )

    def test_convert_original_predictions_with_mask_output(self) -> None:
        """Test converting predictions with mask output."""
        torchvision_detection_model = TorchVisionDetectionModel(
            config_path=TorchVisionConstants.MASKRCNN_CONFIG_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=True,
            image_size=IMAGE_SIZE,
        )

        # prepare image
        image_path = "tests/data/small-vehicles1.jpeg"
        image = read_image(image_path)

        # perform inference
        torchvision_detection_model.perform_inference(image)

        # convert predictions to ObjectPrediction list
        torchvision_detection_model.convert_original_predictions(full_shape=[image.shape[0], image.shape[1]])
        object_prediction_list = torchvision_detection_model.object_prediction_list
        assert isinstance(object_prediction_list, list)
        assert isinstance(object_prediction_list[0], ObjectPrediction)

        # confirm that masks exist
        assert object_prediction_list[0].mask is not None

        # compare
        assert len(object_prediction_list) == 23
        assert object_prediction_list[0].category.id == 3
        assert object_prediction_list[0].category.name == "car"
        np.testing.assert_allclose(object_prediction_list[0].bbox.to_xywh(), [448, 306, 42, 34], atol=1)

    def test_get_prediction_torchvision(self) -> None:
        """Test full-image prediction with TorchVision model."""
        # init model
        torchvision_detection_model = TorchVisionDetectionModel(
            config_path=TorchVisionConstants.FASTERRCNN_CONFIG_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=False,
            image_size=IMAGE_SIZE,
        )
        torchvision_detection_model.load_model()

        # prepare image
        image_path = "tests/data/small-vehicles1.jpeg"
        image = read_image(image_path)

        # get full sized prediction
        prediction_result = get_prediction(
            image=image,
            detection_model=torchvision_detection_model,
            shift_amount=[0, 0],
            full_shape=None,
            postprocess=None,
        )
        object_prediction_list = prediction_result.object_prediction_list

        # compare
        assert len(object_prediction_list) == 13
        assert object_prediction_list[0].category.id == 3
        assert object_prediction_list[0].category.name == "car"
        np.testing.assert_almost_equal(
            object_prediction_list[0].bbox.to_xywh(), [320.74, 319.55, 59.17, 46.51], decimal=1
        )

    def test_get_sliced_prediction_torchvision(self) -> None:
        """Test sliced prediction with TorchVision model."""
        # init model
        torchvision_detection_model = TorchVisionDetectionModel(
            config_path=TorchVisionConstants.FASTERRCNN_CONFIG_PATH,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            device=MODEL_DEVICE,
            category_remapping=None,
            load_at_init=False,
            image_size=IMAGE_SIZE,
        )
        torchvision_detection_model.load_model()

        # prepare image
        image_path = "tests/data/small-vehicles1.jpeg"

        slice_height = 512
        slice_width = 512
        overlap_height_ratio = 0.1
        overlap_width_ratio = 0.2
        postprocess_type = "GREEDYNMM"
        match_metric = "IOS"
        match_threshold = 0.5
        class_agnostic = True

        def progress_callback(progress: int, total: int) -> None:
            print(f"Progress: {progress}/{total} slices processed.")

        # get sliced prediction
        prediction_result = get_sliced_prediction(
            image=image_path,
            detection_model=torchvision_detection_model,
            batch_size=4,
            slice_height=slice_height,
            slice_width=slice_width,
            overlap_height_ratio=overlap_height_ratio,
            overlap_width_ratio=overlap_width_ratio,
            perform_standard_pred=False,
            postprocess_type=postprocess_type,
            postprocess_match_threshold=match_threshold,
            postprocess_match_metric=match_metric,
            postprocess_class_agnostic=class_agnostic,
            progress_bar=True,
            progress_callback=progress_callback,
        )
        object_prediction_list = prediction_result.object_prediction_list

        # compare
        assert len(object_prediction_list) == 20
        assert object_prediction_list[0].category.id == 3
        assert object_prediction_list[0].category.name == "car"
        np.testing.assert_almost_equal(
            object_prediction_list[0].bbox.to_xywh(), [765.81, 259.37, 28.62, 24.63], decimal=1
        )


def test_load_checkpoint_saved_on_a_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Weights that were saved from a CUDA model also load on a machine without a GPU."""
    from functools import partial

    import torch

    build = partial(torchvision.models.detection.ssdlite320_mobilenet_v3_large, weights_backbone=None)
    monkeypatch.setitem(MODEL_NAME_TO_CONSTRUCTOR, "ssdlite320_mobilenet_v3_large", build)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("model_name: ssdlite320_mobilenet_v3_large\nnum_classes: 3\n")
    state_dict = build(num_classes=3, weights=None).state_dict()
    with monkeypatch.context() as patch:
        # mark the saved tensors as CUDA tensors, which needs no GPU here
        patch.setattr(torch.serialization, "location_tag", lambda storage: "cuda:0")
        torch.save(state_dict, tmp_path / "model.pt")

    model = TorchVisionDetectionModel(
        model_path=str(tmp_path / "model.pt"), config_path=str(config_path), device=MODEL_DEVICE
    )

    loaded = model.model.state_dict()
    assert all(torch.equal(loaded[name], value) for name, value in state_dict.items())


def test_convert_original_predictions_keeps_every_image() -> None:
    """Each image in a batch keeps its own predictions, shift amount and full shape."""
    import torch

    detection_model = TorchVisionDetectionModel(confidence_threshold=0.5, device="cpu", load_at_init=False)
    detection_model._original_predictions = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 20.0, 20.0]]),
            "labels": torch.tensor([3]),
            "scores": torch.tensor([0.9]),
        }
        for _ in range(2)
    ]
    detection_model.convert_original_predictions(shift_amount=[[0, 0], [100, 50]], full_shape=[[200, 200], [200, 200]])

    per_image = detection_model.object_prediction_list_per_image
    assert len(per_image) == 2
    assert list(per_image[0][0].bbox.shift_amount) == [0, 0]
    assert list(per_image[1][0].bbox.shift_amount) == [100, 50]


def test_sliced_prediction_preserves_custom_inference() -> None:
    """Dispatch every tile through a subclass's custom single-image predictor."""
    import torch

    class TileDetector(TorchVisionDetectionModel):
        """Predict tile coordinates through the single-image extension point."""

        def perform_inference(self, image: np.ndarray, image_size: int | None = None) -> None:
            """Emit one known local box per tile."""
            assert image.flags.c_contiguous
            self._original_predictions = [
                {
                    "boxes": torch.tensor([[1, 1, 3, 3]]),
                    "scores": torch.tensor([1.0]),
                    "labels": torch.tensor([1]),
                }
            ]

    model = TileDetector(load_at_init=False, device="cpu", category_mapping={"1": "object"})
    result = get_sliced_prediction(
        np.zeros((16, 32, 3), dtype=np.uint8),
        model,
        slice_height=16,
        slice_width=16,
        overlap_width_ratio=0,
        batch_size=2,
        perform_standard_pred=False,
        verbose=0,
    )
    assert sorted(p.bbox.to_xyxy() for p in result.object_prediction_list) == [[1, 1, 3, 3], [17, 1, 19, 3]]


def test_load_weights_from_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Weights load from model_path with the config's model and class count, a bad file raises TypeError."""
    import functools

    import torch

    from sahi.utils.file import save_yaml
    from sahi.utils.torchvision import MODEL_NAME_TO_CONSTRUCTOR

    # no backbone download, only the weights saved here
    constructor = functools.partial(torchvision.models.detection.ssdlite320_mobilenet_v3_large, weights_backbone=None)
    monkeypatch.setitem(MODEL_NAME_TO_CONSTRUCTOR, "ssdlite320_mobilenet_v3_large", constructor)
    model = constructor(num_classes=3, weights=None)
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    save_yaml({"model_name": "ssdlite320_mobilenet_v3_large", "num_classes": 3}, tmp_path / "config.yml")

    detection_model = TorchVisionDetectionModel(
        model_path=str(tmp_path / "weights.pt"),
        config_path=str(tmp_path / "config.yml"),
        category_mapping={"1": "car", "2": "bus"},
        device="cpu",
    )
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(detection_model.model.state_dict()[name], tensor)
    assert (detection_model.num_categories, detection_model.category_names) == (2, ["car", "bus"])
    assert detection_model.has_mask is False

    (tmp_path / "bad.pt").write_bytes(b"not weights")
    with pytest.raises(TypeError, match="not a valid torchvision model path"):
        TorchVisionDetectionModel(
            model_path=str(tmp_path / "bad.pt"), config_path=str(tmp_path / "config.yml"), device="cpu"
        )


def test_tensor_tiles_match_array_tiles() -> None:
    """Tiles passed as tensors give the same boxes as arrays, at the model's own input size."""
    import torch

    model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        num_classes=3, weights=None, weights_backbone=None
    )
    detection_model = TorchVisionDetectionModel(model=model, confidence_threshold=0.0, device="cpu")
    default_size = (model.transform.min_size, model.transform.max_size)
    tiles = [np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8) for seed in range(2)]

    detection_model.perform_batch_inference(tiles)
    expected = detection_model.original_predictions
    infer = detection_model._tensor_slice_predictor((64, 64, 3))
    assert infer is not None
    infer([torch.from_numpy(tile) for tile in tiles], None)

    assert (model.transform.min_size, model.transform.max_size) == default_size
    for got, want in zip(detection_model.original_predictions, expected):
        torch.testing.assert_close(got["boxes"], want["boxes"])

    class Subclass(TorchVisionDetectionModel):
        pass

    assert Subclass(model=model, device="cpu")._tensor_slice_predictor((64, 64, 3)) is None
