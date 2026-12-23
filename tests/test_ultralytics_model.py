"""Tests for Ultralytics detection model integration."""

from collections.abc import Callable
from typing import Any

import pytest

from sahi.prediction import ObjectPrediction
from sahi.utils.cv import read_image
from sahi.utils.file import download_from_url

from .utils.ultralytics import (
    UltralyticsConstants,
    download_yolo11n_model,
    download_yolo26n_model,
    download_yolo26n_obb_model,
    download_yolo26n_onnx_model,
    download_yolo26n_seg_model,
)

MODEL_DEVICE = "cpu"
CONFIDENCE_THRESHOLD = 0.3
IMAGE_SIZE = 640


def test_load_yolo26_onnx_model() -> None:
    """Test loading a YOLO26 ONNX model."""
    pytest.importorskip("onnxruntime", reason="onnxruntime is not installed")
    from sahi.models.ultralytics import UltralyticsDetectionModel

    download_yolo26n_onnx_model()

    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_ONNX_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        load_at_init=True,
    )

    assert detection_model.model is not None


def test_yolo26_segmentation() -> None:
    """Test YOLO26 segmentation model."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    # init model
    download_yolo26n_seg_model()

    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_SEG_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=True,
        image_size=IMAGE_SIZE,
    )

    # Verify model properties
    assert detection_model.has_mask
    assert detection_model.model.task == "segment"

    # prepare image and run inference
    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)
    detection_model.perform_inference(image)

    # Verify segmentation output
    original_predictions = detection_model.original_predictions
    assert original_predictions
    assert isinstance(original_predictions, list)
    boxes = original_predictions[0][0]  # Boxes
    masks = original_predictions[0][1]  # Masks

    assert len(boxes) > 0
    assert masks.shape[0] == len(boxes)  # One mask per box
    assert len(masks.shape) == 3  # (num_predictions, height, width)


def test_yolo26_segmentation_masks_match_boxes() -> None:
    """Test that YOLO26 masks line up with their boxes when the model input is letterboxed."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    # init model
    download_yolo26n_seg_model()

    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_SEG_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=True,
        image_size=IMAGE_SIZE,
    )

    # a 16:9 image is padded from 640x360 to 640x384 before inference
    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)[:576, :1024]
    detection_model.perform_inference(image)
    detection_model.convert_original_predictions()

    boxes = detection_model.original_predictions[0][0].cpu().numpy()[:, :4]
    object_prediction_list = detection_model.object_prediction_list
    assert len(object_prediction_list) == len(boxes) > 0

    # compare the box around each mask with the box the model predicted
    for object_prediction, box in zip(object_prediction_list, boxes):
        mask_box = object_prediction.bbox.to_xyxy()
        intersection_width = min(mask_box[2], box[2]) - max(mask_box[0], box[0])
        intersection_height = min(mask_box[3], box[3]) - max(mask_box[1], box[1])
        intersection = max(intersection_width, 0) * max(intersection_height, 0)
        union = object_prediction.bbox.area + (box[2] - box[0]) * (box[3] - box[1]) - intersection
        assert intersection / union > 0.7


def test_yolo26_obb() -> None:
    """Test YOLO26 oriented bounding box model."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    # init model
    download_yolo26n_obb_model()

    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_OBB_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=True,
        image_size=640,
    )

    # Verify model task
    assert detection_model.is_obb
    assert detection_model.model.task == "obb"

    # prepare image and run inference
    image_url = "https://ultralytics.com/images/boats.jpg"
    image_path = "tests/data/boats.jpg"
    download_from_url(image_url, to_path=image_path)
    image = read_image(image_path)
    detection_model.perform_inference(image)

    # Verify OBB predictions
    original_predictions = detection_model.original_predictions
    assert original_predictions
    assert isinstance(original_predictions, list)
    boxes = original_predictions[0][0]  # Original box data
    obb_points = original_predictions[0][1]  # OBB points in xyxyxyxy format

    assert len(boxes) > 0
    # Check box format: x1,y1,x2,y2,conf,cls
    assert boxes.shape[1] == 6
    # Check OBB points format
    assert obb_points.shape[1:] == (4, 2)  # (N, 4, 2) format

    # Convert predictions and verify
    detection_model.convert_original_predictions()
    object_prediction_list = detection_model.object_prediction_list

    # Verify converted predictions
    assert len(object_prediction_list) == len(boxes)
    for object_prediction in object_prediction_list:
        # Verify confidence threshold
        assert isinstance(object_prediction, ObjectPrediction)
        assert object_prediction.score.value >= CONFIDENCE_THRESHOLD

        assert object_prediction.mask
        coco_segmentation = object_prediction.mask.segmentation
        # Verify segmentation exists (converted from OBB)
        assert coco_segmentation is not None
        # Verify segmentation is a list of points
        assert isinstance(coco_segmentation, list)
        assert len(coco_segmentation) > 0


def test_paired_tile_results_keep_original_pixels() -> None:
    """Keep the corresponding BGR originals for paired tiles and subsequent ordinary predictions."""
    import numpy as np
    import torch

    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.slicing import slice_image

    download_yolo26n_seg_model()
    adapter = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_SEG_MODEL_PATH, device="cpu", image_size=64
    )
    rgb = np.empty((64, 128, 3), np.uint8)
    rgb[:, :64], rgb[:, 64:] = (24, 119, 200), (211, 12, 69)
    tiles = slice_image(rgb, slice_height=64, slice_width=64, overlap_width_ratio=0).sliced_image_list
    adapter.perform_inference(tiles[0].image)
    infer = adapter._tensor_slice_predictor(tiles[0].image.shape)
    if infer is None:
        pytest.skip("installed predictor does not support exact-size tensor tiles")
    infer([torch.from_numpy(tile.image) for tile in tiles], tiles)
    results = adapter.model.predictor.results
    assert len(results) == len(tiles) == 2
    for result, tile in zip(results, tiles):
        assert np.shares_memory(result.orig_img, tile.image)
        np.testing.assert_array_equal(result.orig_img, tile.image[..., ::-1])
    next_image = np.zeros((32, 64, 3), np.uint8)
    adapter.perform_inference(next_image)
    np.testing.assert_array_equal(adapter.model.predictor.results[0].orig_img, next_image)


@pytest.mark.parametrize(
    ("model_path", "download"),
    [
        (UltralyticsConstants.YOLO11N_MODEL_PATH, download_yolo11n_model),
        (UltralyticsConstants.YOLO26N_MODEL_PATH, download_yolo26n_model),
    ],
)
def test_detection_tiles_match_predictor(model_path: str, download: Callable[[], str]) -> None:
    """Return the same boxes from the direct tile path as from the native detection predictor."""
    from functools import partial

    import numpy as np
    import torch

    from sahi.models._ultralytics_tiles import tile_predictor
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.slicing import slice_image
    from sahi.utils.cv import read_image

    download()
    image = read_image("tests/data/small-vehicles1.jpeg")
    tiles = slice_image(image, slice_height=320, slice_width=320).sliced_image_list[:4]
    adapter = UltralyticsDetectionModel(model_path=model_path, confidence_threshold=0.1, device="cpu", image_size=320)
    adapter.perform_inference(tiles[0].image)
    direct = adapter._tensor_slice_predictor(tiles[0].image.shape)
    if direct is None:
        pytest.skip("installed predictor does not support exact-size tensor tiles")
    assert isinstance(direct, partial) and direct.func == adapter._detect_tensor_tiles
    tensors = [torch.from_numpy(np.ascontiguousarray(tile.image)) for tile in tiles]
    direct(tensors, tiles)
    expected = adapter.original_predictions
    paired = partial(
        adapter._predict_tensor_tiles, predictor=tile_predictor(adapter.model.task_map["detect"]["predictor"])
    )
    paired(tensors, tiles)
    assert sum(len(boxes) for boxes in expected) > 0
    for got, want in zip(expected, adapter.original_predictions):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_compiled_tiles_pad_to_the_current_batch_size() -> None:
    """Pad a short batch for a compiled network to the first batch of the same call, not of an earlier call."""
    import numpy as np
    import torch

    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.slicing import slice_image
    from sahi.utils.cv import read_image

    download_yolo26n_model()
    image = read_image("tests/data/small-vehicles1.jpeg")
    tiles = slice_image(image, slice_height=320, slice_width=320).sliced_image_list[:4]
    adapter = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH, confidence_threshold=0.1, device="cpu", image_size=320
    )
    adapter.perform_inference(tiles[0].image)
    if adapter._tensor_slice_predictor(tiles[0].image.shape) is None:
        pytest.skip("installed predictor does not support exact-size tensor tiles")
    sizes: list[int] = []

    def network(backend: Any) -> Callable:
        def run(batch: torch.Tensor) -> Any:
            sizes.append(len(batch))
            return backend(batch)

        return run

    adapter._tile_network = network  # stands in for a compiled network
    tensors = [torch.from_numpy(np.ascontiguousarray(tile.image)) for tile in tiles]

    first = adapter._tensor_slice_predictor(tiles[0].image.shape)
    assert first is not None
    first(tensors, tiles)
    first(tensors[:1], tiles[:1])
    second = adapter._tensor_slice_predictor(tiles[0].image.shape)
    assert second is not None
    second(tensors[:2], tiles[:2])
    second(tensors[:1], tiles[:1])
    assert sizes == [4, 4, 2, 2]
    assert len(adapter.original_predictions) == 1


def test_speed_overrides_follow_device() -> None:
    """Ask for FP16 and channels last only on CUDA, and pass the compile mode through."""
    from ultralytics.cfg import DEFAULT_CFG_DICT

    from sahi.models.ultralytics import UltralyticsDetectionModel

    adapter = UltralyticsDetectionModel(device="cpu", load_at_init=False, half=True, compile="reduce-overhead")
    cpu = adapter._speed_overrides()
    assert "quantize" not in cpu and "half" not in cpu and "channels_last" not in cpu
    if "compile" in DEFAULT_CFG_DICT:
        assert cpu["compile"] == "reduce-overhead"

    adapter.device = "cuda:0"
    cuda = adapter._speed_overrides()
    assert cuda.get("quantize") == 16 or cuda.get("half") is True
    if "channels_last" in DEFAULT_CFG_DICT:
        assert cuda["channels_last"] is True
    assert UltralyticsDetectionModel(device="cpu", load_at_init=False)._speed_overrides() == {}


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("batch_size", [2, 64])
def test_device_tiles_match_host_tiles(batch_size: int) -> None:
    """Crop the same pixels on device whether the frame is uploaded whole or one band of rows per batch."""
    from collections.abc import Callable
    from typing import cast

    import numpy as np

    from sahi.models.base import DetectionModel, predict_slice_batches
    from sahi.slicing import slice_image

    class Recorder:
        device = "cuda:0"
        requires_contiguous_input = False

        def __init__(self) -> None:
            self.seen: list[tuple] = []

        def _tensor_slice_predictor(self, tile_shape: tuple[int, ...]) -> Callable:
            return lambda tensors, batch: self.seen.extend(zip(tensors, batch))

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (700, 900, 3), dtype=np.uint8)
    result = slice_image(frame, slice_height=128, slice_width=160, overlap_height_ratio=0.2, overlap_width_ratio=0.2)
    model = Recorder()
    num_batches = (len(result) + batch_size - 1) // batch_size
    batches = list(predict_slice_batches(cast(DetectionModel, model), result, batch_size, range(num_batches)))
    assert sum(len(b) for b in batches) == len(result) == len(model.seen)
    for tensor, tile in model.seen:
        np.testing.assert_array_equal(tensor.cpu().numpy(), tile.image)


@pytest.mark.parametrize(
    ("options", "out_of_memory", "expected"),
    [
        ({}, False, [320, 1088]),
        ({}, True, [320]),
        ({"standard_pred_image_size": 640}, False, [640]),
    ],
)
def test_standard_pred_sizes(
    options: dict, out_of_memory: bool, expected: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The full image runs at the model's size and the native one, or once at the given size."""
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.predict import get_prediction, get_sliced_prediction

    download_yolo26n_model()
    image = "tests/data/small-vehicles1.jpeg"  # 1068 x 580
    model = UltralyticsDetectionModel(model_path=UltralyticsConstants.YOLO26N_MODEL_PATH, device="cpu", image_size=320)
    get_prediction(image, model)
    had_tensor_path = model._tensor_slice_predictor((320, 320, 3)) is not None
    sizes: list[int] = []
    predict = model._predict

    def record(*args: Any, **kwargs: Any) -> None:
        if out_of_memory and model.image_size == 1088:
            raise RuntimeError("CUDA out of memory")
        predict(*args, **kwargs)
        sizes.append(max(model.model.predictor.imgsz))

    monkeypatch.setattr(model, "_predict", record)
    result = get_sliced_prediction(image, model, 320, 320, **options)

    assert sizes[-len(expected) :] == expected
    assert len(sizes) > len(expected) and set(sizes[: -len(expected)]) == {320}
    assert result.object_prediction_list
    assert model.image_size == 320
    assert (model._tensor_slice_predictor((320, 320, 3)) is not None) == had_tensor_path


def test_exports_have_no_native_size() -> None:
    """Exports have a fixed or a largest size, so the full image runs only at the model's size."""
    from types import SimpleNamespace

    from sahi.models.ultralytics import UltralyticsDetectionModel

    model = UltralyticsDetectionModel(device="cpu", load_at_init=False)
    assert model.native_image_size(765, 1360) == 1376
    model.model = SimpleNamespace(predictor=SimpleNamespace(model=SimpleNamespace(format="engine", dynamic=True)))
    assert model.native_image_size(765, 1360) is None


def test_standard_pred_image_size_needs_a_size_per_call() -> None:
    """SAM 3 reads its size only while loading, so another size is an error instead of being ignored."""
    from sahi.models.sam3 import SAM3DetectionModel
    from sahi.predict import get_sliced_prediction

    model = SAM3DetectionModel(device="cpu", load_at_init=False)
    assert model.native_image_size(1080, 1920) is None
    with pytest.raises(ValueError, match="does not support"):
        get_sliced_prediction("tests/data/small-vehicles1.jpeg", model, standard_pred_image_size=1920)
