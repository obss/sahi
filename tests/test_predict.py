"""Tests for get_prediction, get_sliced_prediction and predict."""

import json
import logging
import re
import shutil
import sys
from collections import Counter
from os import path
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from sahi.models.base import DetectionModel
from sahi.models.ultralytics import UltralyticsDetectionModel
from sahi.postprocess.combine import GreedyNMMPostprocess, NMSPostprocess
from sahi.predict import (
    agg_prediction,
    bbox_sort,
    get_prediction,
    get_slice_predictions,
    get_sliced_prediction,
    predict,
)
from sahi.prediction import ObjectPrediction, PredictionResult
from sahi.utils.cv import read_image
from sahi.utils.file import load_json

from .utils.ultralytics import UltralyticsConstants, download_yolo26n_model

MODEL_DEVICE = "cpu"
CONFIDENCE_THRESHOLD = 0.5
IMAGE_SIZE = 320


class _TwoCategoryModel(DetectionModel):
    """Predicts one "car" (id 0) and one "person" (id 1) box on every image, without weights."""

    def load_model(self) -> None:
        self.set_model(object())

    def set_model(self, model: Any, **kwargs: Any) -> None:
        self.model = model
        self.category_mapping = {"0": "car", "1": "person"}

    def perform_inference(self, image: np.ndarray) -> None:
        self.image_sizes = [*getattr(self, "image_sizes", []), self.image_size]
        self._original_predictions = [([1, 1, 5, 5], 0.9, 0), ([6, 6, 9, 9], 0.8, 1)]

    def _create_object_prediction_list_from_original_predictions(
        self,
        shift_amount_list: list[list[int | float]] | None = [[0, 0]],
        full_shape_list: list[list[int | float]] | None = None,
    ) -> None:
        assert self.category_mapping is not None
        shift_amount = shift_amount_list[0] if shift_amount_list else [0, 0]
        full_shape = full_shape_list[0] if full_shape_list else None
        self._object_prediction_list_per_image = [
            [
                ObjectPrediction(
                    bbox=bbox,
                    score=score,
                    category_id=category_id,
                    category_name=self.category_mapping[str(category_id)],
                    shift_amount=shift_amount,
                    full_shape=full_shape,
                )
                for bbox, score, category_id in self._original_predictions
            ]
        ]


class _NoInferenceModel(DetectionModel):
    """A model without weights that fails the test if any slice reaches it."""

    def load_model(self) -> None:
        self.set_model(object())

    def set_model(self, model: Any, **kwargs: Any) -> None:
        self.model = model

    def perform_inference(self, image: np.ndarray) -> None:
        raise AssertionError("no slice should be predicted")


IMAGE = np.zeros((20, 20, 3), dtype=np.uint8)


def _names(result: PredictionResult) -> list[str]:
    return sorted(p.category.name for p in result.object_prediction_list)


@pytest.mark.parametrize("sliced", [False, True], ids=["standard", "sliced"])
def test_category_remapping_maps_ids_and_keeps_names(sliced: bool) -> None:
    """Keys are the original ids as strings, values the new ids; names stay."""
    model = _TwoCategoryModel(category_remapping={"0": 3, "1": 4}, confidence_threshold=0.3)

    if sliced:
        result = get_sliced_prediction(IMAGE, model, slice_height=20, slice_width=20, perform_standard_pred=False)
    else:
        result = get_prediction(IMAGE, model)

    assert sorted((p.category.id, p.category.name) for p in result.object_prediction_list) == [
        (3, "car"),
        (4, "person"),
    ]


@pytest.mark.parametrize(
    ("category_remapping", "missing"),
    [({"car": 3}, "'0' ('car')"), ({"0": 3}, "'1' ('person')")],
    ids=["name-key", "id-missing"],
)
@pytest.mark.parametrize("sliced", [False, True], ids=["standard", "sliced"])
def test_category_remapping_names_a_missing_id(category_remapping: dict, missing: str, sliced: bool) -> None:
    """A predicted id without a key raises ValueError naming it, not a bare KeyError."""
    model = _TwoCategoryModel(category_remapping=category_remapping, confidence_threshold=0.3)

    with pytest.raises(ValueError, match=re.escape(f"no entry for category id {missing}")):
        if sliced:
            get_sliced_prediction(IMAGE, model, slice_height=20, slice_width=20, perform_standard_pred=False)
        else:
            get_prediction(IMAGE, model)


@pytest.mark.parametrize(
    ("kwargs", "names", "printed"),
    [
        pytest.param({}, ["car", "person"], False, id="default"),
        pytest.param({"exclude_classes_by_name": ["car"]}, ["person"], False, id="exclude-name"),
        pytest.param({"exclude_classes_by_id": {1}}, ["car"], False, id="exclude-id-set"),
        pytest.param({"exclude_classes_by_name": ["car"], "exclude_classes_by_id": [1]}, [], False, id="exclude-both"),
        pytest.param({"postprocess": NMSPostprocess(match_threshold=0.0)}, ["car"], False, id="postprocess"),
        pytest.param({"verbose": 1}, ["car", "person"], True, id="verbose"),
    ],
)
def test_get_prediction_options(kwargs: dict, names: list[str], printed: bool, capsys: pytest.CaptureFixture) -> None:
    result = get_prediction(IMAGE, _TwoCategoryModel(), **kwargs)
    assert _names(result) == names
    assert set(result.durations_in_seconds) == {"prediction", "postprocess"}
    assert ("Prediction performed in" in capsys.readouterr().out) == printed


# each 10 px slice has a car and a person box
CARS = [("car", [1, 1, 5, 5]), ("car", [1, 11, 5, 15]), ("car", [11, 1, 15, 5]), ("car", [11, 11, 15, 15])]
PERSONS = [
    ("person", [6, 6, 9, 9]),
    ("person", [6, 16, 9, 19]),
    ("person", [16, 6, 19, 9]),
    ("person", [16, 16, 19, 19]),
]


@pytest.mark.parametrize(
    ("kwargs", "boxes", "standard_pass", "printed"),
    [
        # kept apart by the default class-aware merge
        pytest.param({"perform_standard_pred": False}, CARS + PERSONS, False, False, id="slices-only"),
        pytest.param({}, CARS + PERSONS, True, False, id="with-standard-pred"),
        pytest.param({"exclude_classes_by_name": ["car"]}, PERSONS, True, False, id="exclude-name"),
        pytest.param({"exclude_classes_by_id": [0, 1]}, [], True, False, id="exclude-ids"),
        pytest.param({"batch_size": 3, "progress_bar": True}, CARS + PERSONS, True, False, id="batched"),
        pytest.param({"merge_buffer_length": 1, "verbose": 2}, CARS + PERSONS, True, True, id="merge-buffer"),
        # one merged box covers the whole image
        pytest.param(
            {"postprocess_match_threshold": 0.0, "postprocess_class_agnostic": True},
            [("car", [1, 1, 19, 19])],
            True,
            False,
            id="merge-everything",
        ),
        # a low confidence switches to NMS, which keeps one box instead of merging
        pytest.param(
            {"confidence_threshold": 0.05, "postprocess_match_threshold": 0.0, "postprocess_class_agnostic": True},
            CARS[:1],
            True,
            False,
            id="low-confidence",
        ),
    ],
)
def test_get_sliced_prediction_options(
    kwargs: dict, boxes: list, standard_pass: bool, printed: bool, capsys: pytest.CaptureFixture
) -> None:
    """Slicing a 20 px image into four 10 px slices, with the options get_sliced_prediction takes."""
    model = _TwoCategoryModel(confidence_threshold=0.3, image_size=64)
    calls = []

    result = get_sliced_prediction(
        IMAGE,
        model,
        slice_height=10,
        slice_width=10,
        overlap_height_ratio=0,
        overlap_width_ratio=0,
        progress_callback=lambda done, total: calls.append((done, total)),
        standard_pred_image_size=32,
        **kwargs,
    )

    assert [(p.category.name, p.bbox.to_xyxy()) for p in result.object_prediction_list] == boxes
    assert calls[-1] == (4, 4)
    assert (model.confidence_threshold, model.image_size) == (0.3, 64)
    # the standard pass on the full image uses its own input size
    assert model.image_sizes == [64] * 4 + [32] * standard_pass
    assert ("Slicing performed in" in capsys.readouterr().out) == printed


def test_get_sliced_prediction_low_confidence_warns(caplog: pytest.LogCaptureFixture) -> None:
    model = _TwoCategoryModel(confidence_threshold=0.05)
    with caplog.at_level(logging.WARNING, logger="sahi"):
        get_sliced_prediction(IMAGE, model, slice_height=10, slice_width=10, force_postprocess_type=True)
    assert "Switching postprocess" not in caplog.text
    with caplog.at_level(logging.WARNING, logger="sahi"):
        get_sliced_prediction(IMAGE, model, slice_height=10, slice_width=10)
    assert "Switching postprocess type/metric to NMS/IOU" in caplog.text


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"postprocess_type": "FOO"}, "postprocess_type should be one of", id="unknown-type"),
        pytest.param({"postprocess_type": "nms"}, "postprocess_type should be one of", id="lower-case-type"),
        # the type is checked before a low confidence switches it to NMS
        pytest.param(
            {"postprocess_type": "FOO", "confidence_threshold": 0.05}, "should be one of", id="low-confidence"
        ),
        pytest.param(
            {"postprocess_type": "nms", "confidence_threshold": 0.05}, "should be one of", id="low-confidence-nms"
        ),
        pytest.param({"batch_size": 0}, "batch_size must be >= 1", id="batch-size"),
        pytest.param({"detection_model": None}, "detection_model must be provided", id="no-model"),
    ],
)
def test_get_sliced_prediction_rejects_invalid_input(kwargs: dict, match: str) -> None:
    """Invalid input raises before any slice is predicted."""
    kwargs = {"detection_model": _NoInferenceModel(), **kwargs}
    with pytest.raises(ValueError, match=match):
        get_sliced_prediction(np.zeros((64, 64, 3), dtype=np.uint8), slice_height=32, slice_width=32, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "names"),
    [
        pytest.param({}, ["car", "person"], id="default"),
        pytest.param({"batch_size": 3}, ["car", "person"], id="batched"),
        pytest.param({"exclude_classes_by_name": ["car"]}, ["person"], id="exclude-name"),
        pytest.param({"exclude_classes_by_id": [0, 1]}, [], id="exclude-ids"),
        pytest.param({"confidence_threshold": 0.85}, ["car"], id="confidence"),
    ],
)
def test_get_slice_predictions_options(kwargs: dict, names: list[str]) -> None:
    """Each slice comes back once, in slicing order, with its own boxes in full image coordinates."""

    class ThresholdModel(_TwoCategoryModel):
        def perform_inference(self, image: np.ndarray) -> None:
            super().perform_inference(image)
            self._original_predictions = [p for p in self._original_predictions if p[1] >= self.confidence_threshold]

    model = ThresholdModel(confidence_threshold=0.3)
    slices = get_slice_predictions(
        IMAGE, model, slice_height=10, slice_width=10, overlap_height_ratio=0, overlap_width_ratio=0, **kwargs
    )

    boxes = {"car": [1, 1, 5, 5], "person": [6, 6, 9, 9]}
    assert [(s.bbox, [(p.category.name, p.bbox.to_xyxy()) for p in s.object_prediction_list]) for s in slices] == [
        ([x, y, x + 10, y + 10], [(name, [a + b for a, b in zip(boxes[name], [x, y, x, y])]) for name in names])
        for x, y in [(0, 0), (10, 0), (0, 10), (10, 10)]
    ]
    assert repr(slices[0]) == f"SlicePrediction<bbox: [0, 0, 10, 10], predictions: {len(names)}>"
    assert model.confidence_threshold == 0.3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"batch_size": 0}, "batch_size must be >= 1", id="batch-size"),
        pytest.param({"detection_model": None}, "detection_model must be provided", id="no-model"),
    ],
)
def test_get_slice_predictions_rejects_invalid_input(kwargs: dict, match: str) -> None:
    kwargs = {"detection_model": _NoInferenceModel(), **kwargs}
    with pytest.raises(ValueError, match=match):
        get_slice_predictions(IMAGE, **kwargs)


def test_get_slice_predictions_merge_to_the_sliced_prediction() -> None:
    """Merging the slices with the default postprocess gives what get_sliced_prediction returns."""
    download_yolo26n_model()
    model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        image_size=IMAGE_SIZE,
    )
    image = read_image("tests/data/small-vehicles1.jpeg")
    kwargs: dict[str, Any] = {"slice_height": 256, "slice_width": 256, "batch_size": 4}

    slices = get_slice_predictions(image, model, **kwargs)
    merge = GreedyNMMPostprocess(match_threshold=0.5, match_metric="IOS", class_agnostic=False)
    merged = merge([p for s in slices for p in s.object_prediction_list])
    expected = get_sliced_prediction(image, model, perform_standard_pred=False, **kwargs).object_prediction_list

    def summary(predictions: list[ObjectPrediction]) -> list:
        return sorted((p.category.id, round(p.score.value, 6), *p.bbox.to_xyxy()) for p in predictions)

    assert sum(len(s.object_prediction_list) for s in slices) > len(merged) > 0
    assert summary(merged) == summary(expected)


def test_agg_prediction() -> None:
    """Boxes are numbered in reading order, rows within the threshold sort by x."""
    assert bbox_sort((5, 0), (0, 3), thresh=5) == 1
    assert bbox_sort((0, 0), (5, 3), thresh=5) == -1
    assert bbox_sort((0, 0), (0, 3), thresh=5) == 0
    assert bbox_sort((0, 9), (5, 0), thresh=5) == 1
    assert bbox_sort((5, 0), (0, 9), thresh=5) == -1
    assert bbox_sort((0, 0), (0, 0), thresh=-1) == 0
    predictions = [
        ObjectPrediction(bbox=box, category_id=0, score=0.9)
        for box in ([50.0, 40, 60, 50], [30.0, 2, 40, 12], [0.0, 0, 10, 10], [0.0, 40, 10, 50])
    ]
    result = PredictionResult(predictions, image=np.zeros((60, 70, 3), dtype=np.uint8))
    assert [annotation["image_id"] for annotation in agg_prediction(result, thresh=5)] == [3, 1, 0, 2]


def _write_video(path: Path, frames: int = 3, size: tuple[int, int] = (32, 24)) -> None:
    fourcc = "MJPG" if path.suffix.lower() in (".avi", ".wmv") else "mp4v"
    # opencv picks the reader from the content and not from the file name
    temp_path = path.with_name("frames" + (".avi" if fourcc == "MJPG" else ".mp4"))
    writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter.fourcc(*fourcc), 10, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), 40 * i, dtype=np.uint8))
    writer.release()
    temp_path.rename(path)


@pytest.mark.parametrize("file_name", ["test.mp4", "clip.wmv", "CLIP.AVI"])
@pytest.mark.parametrize("sliced", [False, True], ids=["standard", "sliced"])
def test_predict_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_name: str, sliced: bool) -> None:
    """Every frame is predicted and written to the exported video, also while it is shown."""
    source = tmp_path / file_name
    _write_video(source)
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda name, image: shown.append(name))
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "waitKey", lambda delay: -1)

    result = predict(
        detection_model=_TwoCategoryModel(),
        source=str(source),
        no_sliced_prediction=not sliced,
        slice_height=16,
        slice_width=16,
        view_video=True,
        export_pickle=True,
        project=str(tmp_path / "runs"),
        return_dict=True,
        verbose=0,
    )

    assert result is not None
    # a blank window first, then each frame
    assert shown == [f"Prediction of {file_name}"] * 4
    pickles = sorted(path.name for path in (result["export_dir"] / "pickles").iterdir())
    assert pickles == [f"{Path(file_name).stem}_frame_{i}.pickle" for i in range(3)]
    capture = cv2.VideoCapture(str(result["export_dir"] / file_name))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    capture.release()


def test_predict_folder_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """Exports keep the folder layout and image names, and images that share a stem get their own name."""
    monkeypatch.chdir(tmp_path)
    # a relative source folder whose name is also part of a file name
    source = Path("frames")
    source.mkdir()
    for file_name in ["frames_01.jpg", "left_frames_01.jpg", "a.jpg", "a.png"]:
        Image.fromarray(np.full((20, 20, 3), 128, dtype=np.uint8)).save(source / file_name)

    for run in range(2):
        result = predict(
            detection_model=_TwoCategoryModel(),
            source=str(source),
            slice_height=10,
            slice_width=10,
            export_pickle=True,
            export_crop=True,
            visual_export_format="jpg",
            project="runs",
            return_dict=True,
            verbose=2,
        )
        assert result is not None
        # each run gets its own folder
        assert result["export_dir"] == Path("runs") / ("exp" if run == 0 else "exp2")

    export_dir = result["export_dir"]
    names = {"frames_01", "left_frames_01", "a", "a_2"}
    assert {
        str(p.relative_to(export_dir / "pickles").with_suffix("")) for p in export_dir.glob("pickles/**/*.*")
    } == names
    assert {
        str(p.relative_to(export_dir / "visuals").with_suffix("")) for p in export_dir.glob("visuals/**/*.*")
    } == names
    assert list(export_dir.glob("crops/a_2_box*_class1.jpg"))
    out = capsys.readouterr().out
    assert "Model loaded in" in out
    assert "Exporting performed in" in out


def test_predict_dataset_json(tmp_path: Path) -> None:
    """A COCO dataset gives a result json and visuals with the ground truth, skipping zero-area boxes."""
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(image_dir / "inside.jpg")
    outside = tmp_path / "outside.jpg"
    Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(outside)
    dataset = {
        "images": [
            {"id": 7, "file_name": "inside.jpg", "height": 20, "width": 30},
            # an absolute file name outside the source folder
            {"id": 8, "file_name": str(outside), "height": 20, "width": 30},
        ],
        "annotations": [
            {"id": 1, "image_id": 7, "category_id": 0, "bbox": [2, 2, 10, 10], "area": 100, "iscrowd": 0},
            {"id": 2, "image_id": 7, "category_id": 0, "bbox": [5, 5, 0, 0], "area": 0, "iscrowd": 0},
            {
                "id": 3,
                "image_id": 8,
                "category_id": 1,
                "bbox": [1, 1, 4, 4],
                "segmentation": [[1, 1, 5, 1, 5, 5, 1, 5]],
                "area": 16,
                "iscrowd": 0,
            },
        ],
        "categories": [{"id": 0, "name": "car"}, {"id": 1, "name": "person"}],
    }
    dataset_json_path = tmp_path / "dataset.json"
    dataset_json_path.write_text(json.dumps(dataset))

    result = predict(
        detection_model=_TwoCategoryModel(),
        source=str(image_dir),
        dataset_json_path=str(dataset_json_path),
        no_sliced_prediction=True,
        project=str(tmp_path / "runs"),
        return_dict=True,
        verbose=0,
    )

    assert result is not None
    export_dir = result["export_dir"]
    coco_results = load_json(str(export_dir / "result.json"))
    assert sorted({r["image_id"] for r in coco_results}) == [7, 8]
    assert len(coco_results) == 4
    assert sorted(p.name for p in (export_dir / "visuals_with_gt").iterdir()) == ["inside.png", "outside.png"]


def test_predict_rejects_invalid_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be True at the same time"):
        predict(detection_model=_TwoCategoryModel(), no_standard_prediction=True, no_sliced_prediction=True)
    assert predict(detection_model=_TwoCategoryModel(), source=None, project=str(tmp_path)) is None


def test_source_image_is_decoded_once_per_sliced_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sliced run decodes the source file once, not once per result it builds.

    Slicing already holds the decoded array and every slice is a view into it,
    so the standard pass and both PredictionResults reuse it.
    """
    import sahi.predict
    import sahi.prediction
    import sahi.slicing
    from sahi.utils.cv import read_image_as_pil

    decodes = []

    def counting_read(image: Any, *args: Any, **kwargs: Any) -> Any:
        # only a path or URL costs a decode; an array or PIL image is already open
        if isinstance(image, str):
            decodes.append(image)
        return read_image_as_pil(image, *args, **kwargs)

    for module in (sahi.slicing, sahi.predict, sahi.prediction):
        monkeypatch.setattr(module, "read_image_as_pil", counting_read, raising=False)

    result = get_sliced_prediction(
        "tests/data/small-vehicles1.jpeg", _TwoCategoryModel(), slice_height=256, slice_width=256
    )

    assert len(decodes) == 1, f"expected a single decode, got {len(decodes)}: {decodes}"
    # the size still comes back, and the pixels are still reachable on demand
    assert (result.image_width, result.image_height) == result.image.size


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="MMDet tests only run on Python 3.11")
def test_get_prediction_mmdet() -> None:
    """Test full-image prediction with MMDet model."""
    # Skip if mmdet is not installed
    pytest.importorskip("mmdet", reason="MMDet is not installed")
    pytest.importorskip("mmcv", reason="MMCV is not installed")
    pytest.importorskip("mmengine", reason="MMEngine is not installed")

    from sahi.models.mmdet import MmdetDetectionModel
    from sahi.predict import get_prediction
    from sahi.utils.mmdet import MmdetTestConstants, download_mmdet_yolox_tiny_model

    # init model
    download_mmdet_yolox_tiny_model()

    mmdet_detection_model = MmdetDetectionModel(
        model_path=MmdetTestConstants.MMDET_YOLOX_TINY_MODEL_PATH,
        config_path=MmdetTestConstants.MMDET_YOLOX_TINY_CONFIG_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        image_size=IMAGE_SIZE,
    )
    mmdet_detection_model.load_model()

    # prepare image
    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)

    # get full sized prediction
    prediction_result = get_prediction(
        image=image, detection_model=mmdet_detection_model, shift_amount=[0, 0], full_shape=None
    )
    object_prediction_list = prediction_result.object_prediction_list

    # compare
    assert len(object_prediction_list) == 2
    num_person = 0
    for object_prediction in object_prediction_list:
        if object_prediction.category.name == "person":
            num_person += 1
    assert num_person == 0
    num_truck = 0
    for object_prediction in object_prediction_list:
        if object_prediction.category.name == "truck":
            num_truck += 1
    assert num_truck == 0
    num_car = 0
    for object_prediction in object_prediction_list:
        if object_prediction.category.name == "car":
            num_car += 1
    assert num_car == 2


def test_get_prediction_automodel_yolo26() -> None:
    """Test full-image prediction with auto-loaded YOLO26 model."""
    from sahi.auto_model import AutoDetectionModel
    from sahi.predict import get_prediction

    # init model
    download_yolo26n_model()

    yolo26_detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=False,
        image_size=IMAGE_SIZE,
    )
    yolo26_detection_model.load_model()

    # prepare image
    image_path = "tests/data/small-vehicles1.jpeg"
    image = read_image(image_path)

    # get full sized prediction
    prediction_result = get_prediction(
        image=image, detection_model=yolo26_detection_model, shift_amount=[0, 0], full_shape=None, postprocess=None
    )
    object_prediction_list = prediction_result.object_prediction_list

    # assert any object has been detected
    assert len(object_prediction_list) > 0

    # the number of found objects per category
    result_counts = Counter([p.category.name for p in object_prediction_list])

    # the test image shows a lot of cars, so we expect only cars to be detected
    assert result_counts["car"] > 0
    assert result_counts["truck"] == 0
    assert result_counts["person"] == 0


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="MMDet tests only run on Python 3.11")
def test_get_sliced_prediction_mmdet() -> None:
    """Test sliced prediction with MMDet model."""
    # Skip if mmdet is not installed
    pytest.importorskip("mmdet", reason="MMDet is not installed")
    pytest.importorskip("mmcv", reason="MMCV is not installed")
    pytest.importorskip("mmengine", reason="MMEngine is not installed")

    from sahi.models.mmdet import MmdetDetectionModel
    from sahi.predict import get_sliced_prediction
    from sahi.utils.mmdet import MmdetTestConstants, download_mmdet_yolox_tiny_model

    # init model
    download_mmdet_yolox_tiny_model()

    mmdet_detection_model = MmdetDetectionModel(
        model_path=MmdetTestConstants.MMDET_YOLOX_TINY_MODEL_PATH,
        config_path=MmdetTestConstants.MMDET_YOLOX_TINY_CONFIG_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=False,
        image_size=IMAGE_SIZE,
    )
    mmdet_detection_model.load_model()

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

    # get sliced prediction
    prediction_result = get_sliced_prediction(
        image=image_path,
        detection_model=mmdet_detection_model,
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
        progress_callback=None,
    )
    object_prediction_list = prediction_result.object_prediction_list

    # compare
    assert len(object_prediction_list) == 15
    num_person = 0
    for object_prediction in object_prediction_list:
        if object_prediction.category.name == "person":
            num_person += 1
    assert num_person == 0
    num_truck = 0
    for object_prediction in object_prediction_list:
        if object_prediction.category.name == "truck":
            num_truck += 1
    assert num_truck == 0
    num_car = 0
    for object_prediction in object_prediction_list:
        if object_prediction.category.name == "car":
            num_car += 1
    assert num_car == 15


def test_confidence_threshold_override_yolo26() -> None:
    """Per-call confidence_threshold override takes effect and is always restored."""
    download_yolo26n_model()

    model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH,
        confidence_threshold=0.3,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=False,
        image_size=IMAGE_SIZE,
    )
    model.load_model()
    original = model.confidence_threshold

    image_path = "tests/data/small-vehicles1.jpeg"

    # override filters more aggressively than the baseline
    baseline = get_prediction(image=image_path, detection_model=model, postprocess=None)
    high = get_prediction(image=image_path, detection_model=model, confidence_threshold=0.99, postprocess=None)
    assert len(high.object_prediction_list) <= len(baseline.object_prediction_list)
    assert model.confidence_threshold == original

    # sliced path: threshold sweep should be monotonically non-increasing in count
    counts = []
    for thresh in (0.2, 0.5, 0.9):
        res = get_sliced_prediction(
            image=image_path,
            detection_model=model,
            confidence_threshold=thresh,
            slice_height=512,
            slice_width=512,
            overlap_height_ratio=0.1,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
        )
        counts.append(len(res.object_prediction_list))
        assert model.confidence_threshold == original
    assert counts == sorted(counts, reverse=True)

    # threshold must be restored even if inference raises
    original_perform_inference = model.perform_inference

    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("inference failure")

    model.perform_inference = boom
    try:
        with pytest.raises(RuntimeError):
            get_prediction(image=image_path, detection_model=model, confidence_threshold=0.123, postprocess=None)
        assert model.confidence_threshold == original
    finally:
        model.perform_inference = original_perform_inference


def test_get_sliced_prediction_batch_size() -> None:
    """Test that different batch sizes produce identical results."""
    download_yolo26n_model()

    yolo26_detection_model = UltralyticsDetectionModel(
        model_path=UltralyticsConstants.YOLO26N_MODEL_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        device=MODEL_DEVICE,
        category_remapping=None,
        load_at_init=False,
        image_size=IMAGE_SIZE,
    )
    yolo26_detection_model.load_model()

    image_path = "tests/data/small-vehicles1.jpeg"
    common_kwargs: dict[str, Any] = dict(
        image=image_path,
        detection_model=yolo26_detection_model,
        slice_height=512,
        slice_width=512,
        overlap_height_ratio=0.1,
        overlap_width_ratio=0.2,
        perform_standard_pred=False,
        postprocess_type="GREEDYNMM",
        postprocess_match_threshold=0.5,
        postprocess_match_metric="IOS",
        postprocess_class_agnostic=True,
    )

    result_bs1 = get_sliced_prediction(**common_kwargs, batch_size=1)
    result_bs4 = get_sliced_prediction(**common_kwargs, batch_size=4)

    preds_bs1 = result_bs1.object_prediction_list
    preds_bs4 = result_bs4.object_prediction_list

    # the test image only shows cars
    assert {pred.category.name for pred in preds_bs1} == {"car"}
    assert len(preds_bs1) == len(preds_bs4), (
        f"batch_size=1 gave {len(preds_bs1)} predictions, batch_size=4 gave {len(preds_bs4)}"
    )

    def serialize_pred(pred: Any) -> tuple[Any, ...]:
        return (
            pred.category.id,
            pred.category.name,
            tuple(round(c, 2) for c in pred.bbox.to_voc_bbox()),
            round(pred.score.value, 4),
        )

    set_bs1 = sorted(serialize_pred(p) for p in preds_bs1)
    set_bs4 = sorted(serialize_pred(p) for p in preds_bs4)
    assert set_bs1 == set_bs4, "batch_size=1 and batch_size=4 should produce identical predictions"


@pytest.mark.skipif(sys.version_info[:2] != (3, 11), reason="MMDet tests only run on Python 3.11")
def test_mmdet_yolox_tiny_prediction() -> None:
    """Test MMDet YOLOX tiny model prediction and export."""
    # Skip if mmdet is not installed
    pytest.importorskip("mmdet", reason="MMDet is not installed")
    pytest.importorskip("mmcv", reason="MMCV is not installed")
    pytest.importorskip("mmengine", reason="MMEngine is not installed")

    from sahi.predict import predict
    from sahi.utils.mmdet import MmdetTestConstants, download_mmdet_yolox_tiny_model

    # init model
    download_mmdet_yolox_tiny_model()

    postprocess_type = "GREEDYNMM"
    match_metric = "IOS"
    match_threshold = 0.5
    class_agnostic = True

    # prepare paths
    dataset_json_path = "tests/data/coco_utils/terrain_all_coco.json"
    source = "tests/data/coco_utils/"
    project_dir = "tests/data/predict_result"

    # get sliced prediction
    if path.isdir(project_dir):
        shutil.rmtree(project_dir, ignore_errors=True)
    predict(
        model_type="mmdet",
        model_path=MmdetTestConstants.MMDET_YOLOX_TINY_MODEL_PATH,
        model_config_path=MmdetTestConstants.MMDET_YOLOX_TINY_CONFIG_PATH,
        model_confidence_threshold=CONFIDENCE_THRESHOLD,
        model_device=MODEL_DEVICE,
        model_category_mapping=None,
        model_category_remapping=None,
        source=source,
        no_sliced_prediction=False,
        no_standard_prediction=True,
        slice_height=512,
        slice_width=512,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
        postprocess_type=postprocess_type,
        postprocess_match_metric=match_metric,
        postprocess_match_threshold=match_threshold,
        postprocess_class_agnostic=class_agnostic,
        novisual=True,
        export_pickle=False,
        export_crop=False,
        dataset_json_path=dataset_json_path,
        project=project_dir,
        name="exp",
        verbose=1,
    )
