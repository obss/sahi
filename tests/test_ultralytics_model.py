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


def test_cpu_workers_match_one_worker() -> None:
    """Slices that run at the same time on the CPU give the same predictions and progress as one after another."""
    pytest.importorskip("onnxruntime", reason="onnxruntime is not installed")
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.predict import get_sliced_prediction

    download_yolo26n_onnx_model()
    image = read_image("tests/data/small-vehicles1.jpeg")[:, :640]
    results = []
    for cpu_workers in (1, 3):
        model = UltralyticsDetectionModel(
            model_path=UltralyticsConstants.YOLO26N_ONNX_MODEL_PATH,
            confidence_threshold=0.05,
            device="cpu",
            cpu_workers=cpu_workers,
        )
        progress: list[tuple[int, int]] = []
        result = get_sliced_prediction(
            image,
            model,
            slice_height=320,
            slice_width=320,
            batch_size=2,
            force_postprocess_type=True,
            verbose=0,
            progress_callback=lambda done, total: progress.append((done, total)),
        )
        assert (model._workers is not None) == (cpu_workers > 1)
        model.unload_model()
        assert model._workers is None
        results.append((progress, [p.to_coco_annotation().json for p in result.object_prediction_list]))

    (progress_one, one), (progress_many, many) = results
    assert progress_one == progress_many
    assert len(one) == len(many) > 0
    for got, want in zip(many, one):
        assert got["category_id"] == want["category_id"]
        assert got["bbox"] == pytest.approx(want["bbox"], abs=0.5)


def test_cpu_workers_rejects_negative_numbers() -> None:
    """A negative number of workers is an error."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    with pytest.raises(ValueError, match="cpu_workers"):
        UltralyticsDetectionModel(device="cpu", load_at_init=False, cpu_workers=-1)


@pytest.mark.parametrize(
    ("keys", "device", "options", "task", "expected"),
    [
        pytest.param({"quantize", "channels_last"}, "cpu", {"half": True}, None, {}, id="cpu-half"),
        pytest.param(
            {"quantize", "channels_last"},
            "cuda:0",
            {"half": True},
            None,
            {"quantize": 16, "channels_last": True},
            id="cuda-quantize",
        ),
        # older releases call it half and have no channels_last
        pytest.param(set(), "cuda:0", {"half": True}, None, {"half": True}, id="cuda-half"),
        pytest.param(
            {"compile"}, "cpu", {"compile": "reduce-overhead"}, "segment", {"compile": "reduce-overhead"}, id="compile"
        ),
        # detection tiles are compiled by SAHI itself
        pytest.param({"compile"}, "cpu", {"compile": True}, "detect", {}, id="detect-compile"),
        pytest.param(set(), "cpu", {"compile": True}, "segment", {}, id="no-compile-option"),
        pytest.param({"quantize", "channels_last", "compile"}, "cuda:0", {}, None, {}, id="defaults"),
    ],
)
def test_speed_overrides(
    monkeypatch: pytest.MonkeyPatch, keys: set, device: str, options: dict, task: str | None, expected: dict
) -> None:
    """FP16 and channels last are asked for only on CUDA, in the option names the installed release has."""
    from ultralytics.cfg import DEFAULT_CFG_DICT

    from sahi.models.ultralytics import UltralyticsDetectionModel

    for key in ("quantize", "channels_last", "compile"):
        if key in keys:
            monkeypatch.setitem(DEFAULT_CFG_DICT, key, DEFAULT_CFG_DICT.get(key))
        else:
            monkeypatch.delitem(DEFAULT_CFG_DICT, key, raising=False)
    detection_model = UltralyticsDetectionModel(device="cpu", load_at_init=False, **options)
    detection_model.device = device
    detection_model.model = _fake_model(task=task)
    assert detection_model._speed_overrides() == expected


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


def test_obb_sliced_prediction_keeps_oriented_boxes() -> None:
    """OBB outputs always go through NMS, so a merge postprocess still leaves four-corner polygons."""
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.predict import get_sliced_prediction

    download_yolo26n_obb_model()
    download_from_url("https://ultralytics.com/images/boats.jpg", to_path="tests/data/boats.jpg")
    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_OBB_MODEL_PATH, confidence_threshold=0.3, device="cpu", image_size=320
    )
    image = read_image("tests/data/boats.jpg")[300:940, 600:1240]
    result = get_sliced_prediction(
        image,
        detection_model,
        slice_height=320,
        slice_width=320,
        postprocess_type="GREEDYNMM",
        postprocess_match_threshold=0.1,
        verbose=0,
    )

    assert result.object_prediction_list
    for prediction in result.object_prediction_list:
        assert prediction.mask is not None
        assert [len(polygon) for polygon in prediction.mask.segmentation] == [8]


@pytest.mark.parametrize(
    ("model_type", "class_name", "default_source"),
    [("yolo-world", "YOLOWorld", "yolov8s-worldv2.pt"), ("yoloe", "YOLOE", "yoloe-26s-seg.pt")],
)
def test_open_vocabulary_models(
    monkeypatch: pytest.MonkeyPatch, model_type: str, class_name: str, default_source: str
) -> None:
    """YOLO-World and YOLOE load their default weights and pick up class names set after loading.

    A local YOLO26n stands in for the open vocabulary weights, so nothing is downloaded.
    """
    import ultralytics

    from sahi import AutoDetectionModel
    from sahi.predict import get_prediction

    download_yolo26n_model()
    sources = []

    def load(source: str) -> ultralytics.YOLO:
        sources.append(source)
        return ultralytics.YOLO(UltralyticsConstants.YOLO26N_MODEL_PATH)

    monkeypatch.setattr(ultralytics, class_name, load)
    detection_model = AutoDetectionModel.from_pretrained(
        model_type=model_type, confidence_threshold=0.3, device="cpu", image_size=320
    )
    image = read_image("tests/data/small-vehicles1.jpeg")

    assert sources == [default_source]
    assert {p.category.name for p in get_prediction(image, detection_model).object_prediction_list} == {"car"}
    # set_classes renames the classes of a loaded model, the next prediction uses the new names
    detection_model.model.model.names = [f"prompt {i}" for i in range(80)]
    assert {p.category.name for p in get_prediction(image, detection_model).object_prediction_list} == {"prompt 2"}


@pytest.mark.parametrize(
    ("model_type", "model_path"),
    [
        pytest.param("ultralytics", None, id="ultralytics-no-path"),
        pytest.param("ultralytics", "garbage.pt", id="ultralytics"),
        pytest.param("rtdetr", "garbage.pt", id="rtdetr"),
        pytest.param("yolo-world", "garbage.pt", id="yolo-world"),
        pytest.param("yoloe", "garbage.pt", id="yoloe"),
        pytest.param(
            "libreyolo",
            "garbage.pt",
            id="libreyolo",
            marks=pytest.mark.skipif(
                __import__("importlib.util").util.find_spec("libreyolo") is None, reason="libreyolo is not installed"
            ),
        ),
    ],
)
def test_load_rejects_invalid_weights(tmp_path: Any, model_type: str, model_path: str | None) -> None:
    """A file that is not a model raises TypeError about the model path."""
    from sahi import AutoDetectionModel

    if model_path is not None:
        (tmp_path / model_path).write_bytes(b"not a model")
        model_path = str(tmp_path / model_path)
    with pytest.raises(TypeError, match="model path"):
        AutoDetectionModel.from_pretrained(model_type=model_type, model_path=model_path, device="cpu")


def _fake_model(**attributes: Any) -> Any:
    """An object with only the attributes an exported Ultralytics model may lack."""
    from types import SimpleNamespace

    return SimpleNamespace(**attributes)


@pytest.mark.parametrize(
    ("attributes", "model_path", "category_mapping", "names", "has_mask", "is_obb"),
    [
        pytest.param({"names": {0: "a"}, "overrides": {"task": "segment"}}, None, None, ["a"], True, False, id="pt"),
        pytest.param({"names": {}, "task": "obb"}, None, {"0": "x", "1": "y"}, ["x", "y"], False, True, id="task"),
        pytest.param({}, "model-seg.onnx", {"0": "x"}, ["x"], True, False, id="seg-path"),
        pytest.param({}, "model-obb.onnx", {"0": "x"}, ["x"], False, True, id="obb-path"),
    ],
)
def test_model_properties_without_metadata(
    attributes: dict,
    model_path: str | None,
    category_mapping: dict | None,
    names: list[str],
    has_mask: bool,
    is_obb: bool,
) -> None:
    """Exported models without names or task fall back to category_mapping and the file name."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    detection_model = UltralyticsDetectionModel(
        model_path=model_path, category_mapping=category_mapping, device="cpu", load_at_init=False
    )
    detection_model.model = _fake_model(**attributes)

    assert (detection_model.has_mask, detection_model.is_obb) == (has_mask, is_obb)
    assert detection_model.category_names == names
    assert detection_model.num_categories == len(names)


def test_model_without_names_or_weights_raises() -> None:
    from sahi.models.ultralytics import UltralyticsDetectionModel

    detection_model = UltralyticsDetectionModel(device="cpu", load_at_init=False)
    with pytest.raises(ValueError, match="Model is not loaded"):
        detection_model.perform_inference(read_image("tests/data/small-vehicles1.jpeg"))
    detection_model.model = _fake_model()
    with pytest.raises(ValueError, match="provide category_mapping"):
        _ = detection_model.category_names
    with pytest.raises(ValueError, match="provide category_mapping"):
        _ = detection_model.num_categories
    assert (detection_model.has_mask, detection_model.is_obb) == (False, False)


def test_failed_compile_falls_back_to_the_plain_network(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A compiler that fails at the first batch leaves the boxes of the uncompiled network, with a warning."""
    import logging

    import numpy as np
    import torch

    from sahi.models.ultralytics import UltralyticsDetectionModel
    from sahi.slicing import slice_image

    download_yolo26n_model()
    image = read_image("tests/data/small-vehicles1.jpeg")
    tiles = slice_image(image, slice_height=320, slice_width=320).sliced_image_list[:2]
    tensors = [torch.from_numpy(np.ascontiguousarray(tile.image)) for tile in tiles]
    results = []
    for compile_mode in (False, "max-autotune"):
        adapter = UltralyticsDetectionModel(
            model_path=UltralyticsConstants.YOLO26N_MODEL_PATH,
            confidence_threshold=0.1,
            device="cpu",
            image_size=320,
            compile=compile_mode,
        )
        adapter.perform_inference(tiles[0].image)
        direct = adapter._tensor_slice_predictor(tiles[0].image.shape)
        if direct is None:
            pytest.skip("installed predictor does not support exact-size tensor tiles")
        modes = []

        def failing_compile(net: Any, mode: str, dynamic: bool) -> Callable:
            modes.append(mode)

            def run(batch: torch.Tensor) -> Any:
                raise RuntimeError("no compiler")

            return run

        monkeypatch.setattr(torch, "compile", failing_compile)
        with caplog.at_level(logging.WARNING, logger="sahi"):
            direct(tensors, tiles)
            direct(tensors, tiles)
        results.append(adapter.original_predictions)
        assert modes == ([] if compile_mode is False else ["max-autotune"])

    assert "torch.compile failed, running the network uncompiled: no compiler" in caplog.text
    assert sum(len(boxes) for boxes in results[0]) > 0
    for got, want in zip(results[1], results[0]):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("attributes", "predictions", "expected", "warned"),
    [
        pytest.param(
            {"names": {0: "car"}, "task": "detect"},
            [[5, 5, 5, 9, 0.9, 0], [1, 1, 4, 4, 0.8, 0]],
            [[1, 1, 4, 4]],
            True,
            id="zero-width-box",
        ),
        pytest.param({"names": {0: "car"}, "task": "detect"}, [], [], False, id="no-boxes"),
        # a mask with no pixels has no polygon, so the box is dropped too
        pytest.param({"names": {0: "car"}, "task": "segment"}, [[1, 1, 4, 4, 0.9, 0]], [], False, id="empty-mask"),
    ],
)
def test_conversion_drops_unusable_predictions(
    attributes: dict, predictions: list, expected: list, warned: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Boxes without area and masks without pixels are left out of the predictions."""
    import logging

    import torch

    from sahi.models.ultralytics import UltralyticsDetectionModel

    detection_model = UltralyticsDetectionModel(device="cpu", load_at_init=False)
    detection_model.set_model(_fake_model(**attributes))
    boxes = torch.tensor(predictions, dtype=torch.float32).reshape(-1, 6)
    masks = torch.zeros((len(boxes), 8, 8))
    detection_model._original_predictions = [(boxes, masks) if attributes["task"] == "segment" else boxes]
    detection_model._original_shapes = [(8, 8, 3)]
    with caplog.at_level(logging.WARNING, logger="sahi"):
        detection_model.convert_original_predictions()

    assert [p.bbox.to_xyxy() for p in detection_model.object_prediction_list] == expected
    assert ("ignoring invalid prediction" in caplog.text) == warned


@pytest.mark.parametrize(("task", "fuse"), [(None, False), ("detect", True)], ids=["default", "task-and-fuse"])
def test_load_options(task: str | None, fuse: bool) -> None:
    """The task is passed to Ultralytics and fuse merges the batch norm layers after loading."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    download_yolo26n_model()
    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH, device="cpu", task=task, fuse=fuse
    )
    assert detection_model.model.task == "detect"
    assert detection_model.model.model.is_fused() == fuse
    assert detection_model.category_mapping is not None
    assert detection_model.category_mapping["2"] == "car"
