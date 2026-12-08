"""Tests for Ultralytics detection model integration."""

import pytest

from sahi.prediction import ObjectPrediction
from sahi.utils.cv import read_image
from sahi.utils.file import download_from_url

from .utils.ultralytics import (
    UltralyticsConstants,
    download_yolo26n_model,
    download_yolo26n_obb_model,
    download_yolo26n_onnx_model,
    download_yolo26n_seg_model,
)

MODEL_DEVICE = "cpu"
CONFIDENCE_THRESHOLD = 0.3
IMAGE_SIZE = 640


def test_load_yolo26_model() -> None:
    """Test loading a YOLO26 detection model."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    download_yolo26n_model()

    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=True,
    )

    assert detection_model.model is not None
    assert hasattr(detection_model.model, "task")
    assert detection_model.model.task == "detect"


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


def test_perform_inference_yolo26() -> None:
    """Test inference with YOLO26 model."""
    from sahi.models.ultralytics import UltralyticsDetectionModel

    # init model
    download_yolo26n_model()

    detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH,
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
    detection_model.perform_inference(image)
    original_predictions = detection_model.original_predictions
    assert original_predictions
    assert isinstance(original_predictions, list)

    boxes = original_predictions[0].data

    # verify predictions
    assert len(detection_model.category_names) == 80
    for box in boxes:
        assert box[4].item() >= CONFIDENCE_THRESHOLD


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

    download_yolo26n_model()
    adapter = UltralyticsDetectionModel(model_path=UltralyticsConstants.YOLO26N_MODEL_PATH, device="cpu", image_size=64)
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
