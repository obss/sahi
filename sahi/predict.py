"""High-level prediction API for object detection."""

import os
import time
from collections.abc import Callable, Collection, Generator, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cmp_to_key
from typing import Any

import numpy as np
from PIL import Image

from sahi.annotation import ObjectAnnotation
from sahi.auto_model import AutoDetectionModel
from sahi.logger import logger
from sahi.models.base import DetectionModel, predict_slice_batches
from sahi.postprocess.backends import postprocess_device
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    LSNMSPostprocess,
    NMMPostprocess,
    NMSPostprocess,
    PostprocessPredictions,
    RotatedNMSPostprocess,
    StitchPostprocess,
)
from sahi.prediction import ObjectPrediction, PredictionResult, SlicePrediction
from sahi.slicing import SliceImageResult, slice_image
from sahi.utils.coco import Coco, CocoImage
from sahi.utils.cv import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    crop_object_predictions,
    cv2,
    get_video_reader,
    read_image_as_pil,
    visualize_object_predictions,
)
from sahi.utils.file import Path, increment_path, list_files, save_json, save_pickle
from sahi.utils.import_utils import check_requirements
from sahi.utils.progress import progress, write

POSTPROCESS_NAME_TO_CLASS: dict[str, Callable[..., PostprocessPredictions]] = {
    "GREEDYNMM": GreedyNMMPostprocess,
    "NMM": NMMPostprocess,
    "NMS": NMSPostprocess,
    "LSNMS": LSNMSPostprocess,
    "STITCH": StitchPostprocess,
}

LOW_MODEL_CONFIDENCE = 0.1

# images that are drawn and saved at the same time, fewer when they are large
MAX_PENDING_VISUALS = 6
MAX_PENDING_IMAGE_BYTES = 200_000_000


def filter_predictions(
    object_prediction_list: list[ObjectPrediction],
    exclude_classes_by_name: Collection[str] | None,
    exclude_classes_by_id: Collection[int] | None,
) -> list[ObjectPrediction]:
    """Filter out predictions whose category matches an exclusion list.

    Args:
        object_prediction_list: list[ObjectPrediction]
            Predictions to filter.
        exclude_classes_by_name: Collection[str] or None
            Category names to exclude.
        exclude_classes_by_id: Collection[int] or None
            Category IDs to exclude.

    Returns:
        list[ObjectPrediction]: Predictions not matching any exclusion criterion.
    """
    if not object_prediction_list:
        return []
    if not exclude_classes_by_name and not exclude_classes_by_id:
        return list(object_prediction_list)
    excluded_names = (
        exclude_classes_by_name
        if isinstance(exclude_classes_by_name, (set, frozenset))
        else set(exclude_classes_by_name or ())
    )
    excluded_ids = (
        exclude_classes_by_id
        if isinstance(exclude_classes_by_id, (set, frozenset))
        else set(exclude_classes_by_id or ())
    )
    return [
        obj_pred
        for obj_pred in object_prediction_list
        if obj_pred.category.name not in excluded_names and obj_pred.category.id not in excluded_ids
    ]


def get_prediction(
    image: str | np.ndarray | Image.Image,
    detection_model: DetectionModel,
    shift_amount: list[int] | None = None,
    full_shape: list[int] | None = None,
    postprocess: PostprocessPredictions | None = None,
    verbose: int = 0,
    exclude_classes_by_name: list[str] | None = None,
    exclude_classes_by_id: list[int] | None = None,
    confidence_threshold: float | None = None,
) -> PredictionResult:
    """Function for performing prediction for given image using given detection_model.

    Args:
        image: str or np.ndarray
            Location of image or numpy image matrix to slice
        detection_model: model.DetectionMode
        shift_amount: List
            To shift the box and mask predictions from sliced image to full
            sized image, should be in the form of [shift_x, shift_y]
        full_shape: List
            Size of the full image, should be in the form of [height, width]
        postprocess: sahi.postprocess.combine.PostprocessPredictions
        verbose: int
            0: no print (default)
            1: print prediction duration
        exclude_classes_by_name: Optional[List[str]]
            None: if no classes are excluded
            List[str]: set of classes to exclude using its/their class label name/s
        exclude_classes_by_id: Optional[List[int]]
            None: if no classes are excluded
            List[int]: set of classes to exclude using one or more IDs
        confidence_threshold: float, optional
            Override the model's confidence threshold for this call only.
            The model's original threshold is restored after the call.

    Example:
        >>> from sahi import AutoDetectionModel
        >>> from sahi.predict import get_prediction
        >>> model = AutoDetectionModel.from_pretrained(
        ...     model_type="ultralytics",
        ...     model_path="yolo26n.pt",
        ...     confidence_threshold=0.3,
        ... )
        >>> # run with a different threshold without changing the model
        >>> result = get_prediction("image.jpg", model, confidence_threshold=0.7)
        >>> print(model.confidence_threshold)  # still 0.3

    Returns:
        PredictionResult: with the attributes
            object_prediction_list: a list of sahi.prediction.ObjectPrediction
            durations_in_seconds: a dict containing elapsed times for profiling
    """
    original_confidence_threshold = detection_model.confidence_threshold
    if confidence_threshold is not None:
        detection_model.confidence_threshold = confidence_threshold

    try:
        durations_in_seconds = dict()
        image_as_arr = read_image_as_pil(image, return_arr=True)

        if shift_amount is None:
            shift_amount = [0, 0]
        if full_shape is None:
            h, w = image_as_arr.shape[:2]
            full_shape = [h, w]

        time_start = time.perf_counter()
        detection_model.perform_inference(
            np.ascontiguousarray(image_as_arr)
            if getattr(detection_model, "requires_contiguous_input", True)
            else image_as_arr
        )
        durations_in_seconds["prediction"] = time.perf_counter() - time_start

        time_start = time.perf_counter()
        detection_model.convert_original_predictions(
            shift_amount=shift_amount,
            full_shape=full_shape,
        )
        object_prediction_list: list[ObjectPrediction] = detection_model.object_prediction_list
        object_prediction_list = filter_predictions(
            object_prediction_list, exclude_classes_by_name, exclude_classes_by_id
        )

        if postprocess is not None:
            with postprocess_device(detection_model.device):
                object_prediction_list = postprocess(object_prediction_list)

        durations_in_seconds["postprocess"] = time.perf_counter() - time_start

        if verbose == 1:
            print("Prediction performed in", durations_in_seconds["prediction"], "seconds.")
    finally:
        detection_model.confidence_threshold = original_confidence_threshold

    return PredictionResult(
        image=image, object_prediction_list=object_prediction_list, durations_in_seconds=durations_in_seconds
    )


def _first_given(*values: Any) -> Any:
    """Return the first value that is not None."""
    return next((value for value in values if value is not None), None)


def _slice_settings(
    detection_model: DetectionModel, slice_height: int | None, slice_width: int | None, batch_size: int | None
) -> tuple[int | None, int | None, int]:
    """Return the slice height, slice width and batch size, taking the ones not given from the preset."""
    preset = detection_model.preset
    batch_size = _first_given(batch_size, preset.get("batch_size"), 1)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    slice_height = _first_given(slice_height, preset.get("slice_height"))
    return slice_height, _first_given(slice_width, preset.get("slice_width")), batch_size


def get_sliced_prediction(
    image: str | np.ndarray | Image.Image,
    detection_model: DetectionModel | None = None,
    slice_height: int | None = None,
    slice_width: int | None = None,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
    perform_standard_pred: bool | None = None,
    postprocess_type: str = "GREEDYNMM",
    postprocess_match_metric: str = "IOS",
    postprocess_match_threshold: float = 0.5,
    postprocess_class_agnostic: bool = False,
    verbose: int = 1,
    merge_buffer_length: int | None = None,
    auto_slice_resolution: bool = True,
    slice_export_prefix: str | None = None,
    slice_dir: str | None = None,
    exclude_classes_by_name: list[str] | None = None,
    exclude_classes_by_id: list[int] | None = None,
    progress_bar: bool = False,
    progress_callback: Callable | None = None,
    batch_size: int | None = None,
    force_postprocess_type: bool = False,
    confidence_threshold: float | None = None,
    standard_pred_image_size: int | None = None,
) -> PredictionResult:
    """Function for slice image + get predicion for each slice + combine predictions in full image.

    Args:
        image: str or np.ndarray
            Location of image or numpy image matrix to slice
        detection_model: model.DetectionModel
            Arguments that are not given come from the ``preset`` the model was loaded with, if any.
        slice_height: int
            Height of each slice.  Defaults to ``None``.
        slice_width: int
            Width of each slice.  Defaults to ``None``.
        overlap_height_ratio: float
            Fractional overlap in height of each window (e.g. an overlap of 0.2 for a window
            of size 512 yields an overlap of 102 pixels).
            Default to ``0.2``.
        overlap_width_ratio: float
            Fractional overlap in width of each window (e.g. an overlap of 0.2 for a window
            of size 512 yields an overlap of 102 pixels).
            Default to ``0.2``.
        perform_standard_pred: bool
            Perform a standard prediction on top of sliced predictions to increase large object
            detection accuracy. Default: True.
        postprocess_type: str
            Type of the postprocess to be used after sliced inference while merging/eliminating predictions.
            Options are 'NMM', 'GREEDYNMM', 'NMS' or 'STITCH'. Default is 'GREEDYNMM'.
        postprocess_match_metric: str
            Metric to be used during object prediction matching after sliced prediction.
            'IOU' for intersection over union, 'IOS' for intersection over smaller area.
        postprocess_match_threshold: float
            Sliced predictions having higher iou than postprocess_match_threshold will be
            postprocessed after sliced prediction.
        postprocess_class_agnostic: bool
            If True, postprocess will ignore category ids.
        verbose: int
            0: no print
            1: print number of slices (default)
            2: print number of slices and slice/prediction durations
        merge_buffer_length: int
            The length of buffer for slices to be used during sliced prediction, which is suitable for low memory.
            It may affect the AP if it is specified. The higher the amount, the closer results to the non-buffered.
            scenario. See [the discussion](https://github.com/obss/sahi/pull/445).
        auto_slice_resolution: bool
            if slice parameters (slice_height, slice_width) are not given,
            it enables automatically calculate these params from image resolution and orientation.
        slice_export_prefix: str
            Prefix for the exported slices. Defaults to None.
        slice_dir: str
            Directory to save the slices. Defaults to None.
        exclude_classes_by_name: Optional[List[str]]
            None: if no classes are excluded
            List[str]: set of classes to exclude using its/their class label name/s
        exclude_classes_by_id: Optional[List[int]]
            None: if no classes are excluded
            List[int]: set of classes to exclude using one or more IDs
        progress_bar: bool
            Whether to show progress bar for slice processing. Default: False.
        progress_callback: callable
            A callback function that will be called after each slice is processed.
            The function should accept two arguments: (current_slice, total_slices)
        batch_size: int
            Number of slices to process in a single batch inference call.
            Increasing this value can improve GPU utilization and throughput.
            Default: 1 (sequential, same as previous behavior).
        force_postprocess_type: bool
            If True, the auto postprocess type switch will be disabled.
            When False (default) and the detection model's confidence threshold is
            below LOW_MODEL_CONFIDENCE (0.1), the postprocess type will be
            automatically switched to NMS/IOU to avoid bounding box enlargement
            from merge operations. STITCH is never switched. Default: False.
        confidence_threshold: float, optional
            Override the model's confidence threshold for this call only.
            The model's original threshold is restored after the call.
        standard_pred_image_size: int, optional
            Input size of the standard prediction on the full image, the same as ``image_size`` of the
            model, which is the default. The slices keep the model's ``image_size``.

    Example:
        >>> from sahi import AutoDetectionModel
        >>> from sahi.predict import get_sliced_prediction
        >>> model = AutoDetectionModel.from_pretrained(
        ...     model_type="ultralytics",
        ...     model_path="yolo26n.pt",
        ...     confidence_threshold=0.3,
        ... )
        >>> # sweep thresholds without recreating the model
        >>> for thresh in [0.3, 0.5, 0.7]:
        ...     result = get_sliced_prediction("image.jpg", model, confidence_threshold=thresh)
        ...     print(thresh, len(result.object_prediction_list))
        >>> print(model.confidence_threshold)  # still 0.3

    Returns:
        PredictionResult: with the attributes
            object_prediction_list: a list of sahi.prediction.ObjectPrediction
            durations_in_seconds: a dict containing elapsed times for profiling
    """
    if detection_model is None:
        raise ValueError("detection_model must be provided for sliced prediction")
    slice_height, slice_width, batch_size = _slice_settings(detection_model, slice_height, slice_width, batch_size)
    preset = detection_model.preset
    perform_standard_pred = _first_given(perform_standard_pred, preset.get("perform_standard_pred"), True)
    standard_pred_image_size = _first_given(standard_pred_image_size, preset.get("standard_pred_image_size"))
    # check the given type before slicing, and before the low confidence and OBB switches replace it
    if postprocess_type not in POSTPROCESS_NAME_TO_CLASS.keys():
        raise ValueError(
            f"postprocess_type should be one of {list(POSTPROCESS_NAME_TO_CLASS.keys())} "
            f"but given as {postprocess_type}"
        )

    original_confidence_threshold = detection_model.confidence_threshold
    original_image_size = detection_model.image_size
    if confidence_threshold is not None:
        detection_model.confidence_threshold = confidence_threshold

    try:
        durations_in_seconds = dict()

        # create slices from full image
        time_start = time.perf_counter()
        slice_image_result = slice_image(
            image=image,
            output_file_name=slice_export_prefix,
            output_dir=slice_dir,
            slice_height=slice_height,
            slice_width=slice_width,
            overlap_height_ratio=overlap_height_ratio,
            overlap_width_ratio=overlap_width_ratio,
            auto_slice_resolution=auto_slice_resolution,
        )
        from sahi.models.ultralytics import UltralyticsDetectionModel

        num_slices = len(slice_image_result)
        durations_in_seconds["slice"] = time.perf_counter() - time_start

        # auto postprocess type switch for low confidence thresholds
        if (
            not force_postprocess_type
            and detection_model.confidence_threshold < LOW_MODEL_CONFIDENCE
            and postprocess_type not in ("NMS", "STITCH")
        ):
            logger.warning(
                f"Switching postprocess type/metric to NMS/IOU since model confidence "
                f"threshold is low ({detection_model.confidence_threshold})."
            )
            postprocess_type = "NMS"
            postprocess_match_metric = "IOU"

        if isinstance(detection_model, UltralyticsDetectionModel) and detection_model.is_obb:
            # Only NMS is supported for OBB model outputs
            postprocess_constructor = RotatedNMSPostprocess
        else:
            postprocess_constructor = POSTPROCESS_NAME_TO_CLASS[postprocess_type]
        postprocess = postprocess_constructor(
            match_threshold=postprocess_match_threshold,
            match_metric=postprocess_match_metric,
            class_agnostic=postprocess_class_agnostic,
        )

        postprocess_time = 0.0
        time_start = time.perf_counter()
        num_batches = (num_slices + batch_size - 1) // batch_size
        if verbose == 1 or verbose == 2:
            write(f"Performing prediction on {num_slices} slices.")

        if progress_bar:
            slice_iterator = progress(range(num_batches), "Processing slices")
        else:
            slice_iterator = range(num_batches)

        object_prediction_list = []
        slices_processed = 0
        for batch in _iter_slice_predictions(
            detection_model,
            slice_image_result,
            batch_size,
            slice_iterator,
            exclude_classes_by_name,
            exclude_classes_by_id,
        ):
            for slice_prediction in batch:
                object_prediction_list.extend(slice_prediction.object_prediction_list)

            slices_processed += len(batch)

            if merge_buffer_length is not None and len(object_prediction_list) > merge_buffer_length:
                postprocess_time_start = time.time()
                with postprocess_device(detection_model.device):
                    object_prediction_list = postprocess(object_prediction_list)
                postprocess_time += time.time() - postprocess_time_start

            if progress_callback is not None:
                progress_callback(slices_processed, num_slices)

        if num_slices > 1 and perform_standard_pred:
            if standard_pred_image_size is not None:
                detection_model.image_size = standard_pred_image_size
            prediction_result = get_prediction(
                # the slicing pass already decoded this, and every slice is a view
                # into it, so reusing it costs nothing and saves a second decode
                image=slice_image_result.original_image if slice_image_result.original_image is not None else image,
                detection_model=detection_model,
                shift_amount=[0, 0],
                full_shape=[slice_image_result.original_image_height, slice_image_result.original_image_width],
                postprocess=None,
                exclude_classes_by_name=exclude_classes_by_name,
                exclude_classes_by_id=exclude_classes_by_id,
            )
            object_prediction_list.extend(prediction_result.object_prediction_list)

        if len(object_prediction_list) > 1:
            postprocess_time_start = time.time()
            with postprocess_device(detection_model.device):
                object_prediction_list = postprocess(object_prediction_list)
            postprocess_time += time.time() - postprocess_time_start

        time_end = time.perf_counter() - time_start
        durations_in_seconds["prediction"] = time_end - postprocess_time
        durations_in_seconds["postprocess"] = postprocess_time

        if verbose == 2:
            print("Slicing performed in", durations_in_seconds["slice"], "seconds.")
            print("Prediction performed in", durations_in_seconds["prediction"], "seconds.")
            print("Postprocessing performed in", durations_in_seconds["postprocess"], "seconds.")
    finally:
        detection_model.confidence_threshold = original_confidence_threshold
        detection_model.image_size = original_image_size

    return PredictionResult(
        image=image, object_prediction_list=object_prediction_list, durations_in_seconds=durations_in_seconds
    )


def _cut_sides(
    box: Sequence[float], region: Sequence[int], full_shape: Sequence[int | float], margin: int = 2
) -> tuple[bool, bool, bool, bool]:
    """Return which sides of a box (left, top, right, bottom) end at a slice border that is not an image border."""
    left, top, right, bottom = region
    height, width = full_shape
    return (
        0 < left >= box[0] - margin,
        0 < top >= box[1] - margin,
        width > right <= box[2] + margin,
        height > bottom <= box[3] + margin,
    )


def _iter_slice_predictions(
    detection_model: DetectionModel,
    slice_image_result: SliceImageResult,
    batch_size: int,
    batch_indices: Iterable[int],
    exclude_classes_by_name: Collection[str] | None,
    exclude_classes_by_id: Collection[int] | None,
) -> Generator[list[SlicePrediction]]:
    """Predict each batch of slices and yield its slices with their predictions in full image coordinates."""
    full_shape: list[int | float] = [
        slice_image_result.original_image_height,
        slice_image_result.original_image_width,
    ]
    excluded_names = set(exclude_classes_by_name) if exclude_classes_by_name else None
    excluded_ids = set(exclude_classes_by_id) if exclude_classes_by_id else None
    for slices in predict_slice_batches(detection_model, slice_image_result, batch_size, batch_indices):
        batch_shifts: list[list[int | float]] = [list(tile.starting_pixel) for tile in slices]
        detection_model.convert_original_predictions(
            shift_amount=batch_shifts,
            full_shape=[full_shape] * len(slices),
        )
        batch = []
        for tile, image_preds in zip(slices, detection_model.object_prediction_list_per_image, strict=True):
            x_min, y_min = map(int, tile.starting_pixel)
            height, width = tile.image.shape[:2]
            predictions = [
                object_prediction.get_shifted_object_prediction()
                for object_prediction in filter_predictions(image_preds, excluded_names, excluded_ids)
                if object_prediction
            ]
            region = [x_min, y_min, x_min + width, y_min + height]
            for prediction in predictions:
                prediction.cut_sides = _cut_sides(prediction.bbox.box, region, full_shape)
                prediction.is_cut = any(prediction.cut_sides)
            batch.append(SlicePrediction(region, predictions))
        yield batch


def get_slice_predictions(
    image: str | np.ndarray | Image.Image,
    detection_model: DetectionModel,
    slice_height: int | None = None,
    slice_width: int | None = None,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
    auto_slice_resolution: bool = True,
    exclude_classes_by_name: list[str] | None = None,
    exclude_classes_by_id: list[int] | None = None,
    batch_size: int | None = None,
    confidence_threshold: float | None = None,
) -> list[SlicePrediction]:
    """Predict every slice of an image and return each slice's predictions, without merging them.

    The image is sliced and predicted the same way as in ``get_sliced_prediction``, but the predictions are not
    merged and no standard prediction on the full image is added. Use it to merge the slices another way, to see which
    slice found an object, or to keep the slice of each prediction in an export.

    Args:
        image: str or np.ndarray or PIL.Image.Image
            Location of image or numpy image matrix to slice.
        detection_model: model.DetectionModel
        slice_height: int
            Height of each slice. Defaults to ``None``.
        slice_width: int
            Width of each slice. Defaults to ``None``.
        overlap_height_ratio: float
            Fractional overlap in height of each window. Default to ``0.2``.
        overlap_width_ratio: float
            Fractional overlap in width of each window. Default to ``0.2``.
        auto_slice_resolution: bool
            If slice parameters (slice_height, slice_width) are not given, compute them from the image resolution and
            orientation.
        exclude_classes_by_name: Optional[List[str]]
            Category names whose predictions are left out.
        exclude_classes_by_id: Optional[List[int]]
            Category ids whose predictions are left out.
        batch_size: int
            Number of slices to process in a single batch inference call. Default: 1.
        confidence_threshold: float, optional
            Override the model's confidence threshold for this call only.

    Returns:
        list[SlicePrediction]: one per slice, in slicing order. Each holds the region of the image the slice covers,
        as [x_min, y_min, x_max, y_max], and the slice's predictions in full image coordinates.

    Example:
        >>> from sahi.postprocess.combine import GreedyNMMPostprocess
        >>> from sahi.predict import get_slice_predictions
        >>> slices = get_slice_predictions("image.jpg", model, slice_height=512, slice_width=512)
        >>> for slice_prediction in slices:
        ...     print(slice_prediction.bbox, len(slice_prediction.object_prediction_list))
        >>> # merge the slices another way
        >>> merge = GreedyNMMPostprocess(match_threshold=0.3, match_metric="IOU")
        >>> merged = merge([p for s in slices for p in s.object_prediction_list])
    """
    if detection_model is None:
        raise ValueError("detection_model must be provided for sliced prediction")
    slice_height, slice_width, batch_size = _slice_settings(detection_model, slice_height, slice_width, batch_size)

    original_confidence_threshold = detection_model.confidence_threshold
    if confidence_threshold is not None:
        detection_model.confidence_threshold = confidence_threshold
    try:
        slice_image_result = slice_image(
            image=image,
            slice_height=slice_height,
            slice_width=slice_width,
            overlap_height_ratio=overlap_height_ratio,
            overlap_width_ratio=overlap_width_ratio,
            auto_slice_resolution=auto_slice_resolution,
        )
        num_batches = (len(slice_image_result) + batch_size - 1) // batch_size
        batches = _iter_slice_predictions(
            detection_model,
            slice_image_result,
            batch_size,
            range(num_batches),
            exclude_classes_by_name,
            exclude_classes_by_id,
        )
        return [slice_prediction for batch in batches for slice_prediction in batch]
    finally:
        detection_model.confidence_threshold = original_confidence_threshold


def bbox_sort(a: tuple, b: tuple, thresh: int | float) -> int:
    """Compare two bounding boxes for reading-order sorting.

    Boxes whose Y-coordinates differ by no more than ``thresh`` are
    considered to be on the same row and are sorted by X-coordinate.
    Otherwise they are sorted by Y-coordinate.

    Args:
        a: tuple
            First bounding box as ``(x, y, w, h)``.
        b: tuple
            Second bounding box as ``(x, y, w, h)``.
        thresh: int or float
            Maximum Y-coordinate difference to treat two boxes as being
            on the same row.

    Returns:
        int: Negative if ``a`` should come first, positive if ``b``
        should come first, zero if equal.
    """
    bbox_a = a
    bbox_b = b

    if abs(bbox_a[1] - bbox_b[1]) <= thresh:
        diff = bbox_a[0] - bbox_b[0]
        return -1 if diff < 0 else (1 if diff > 0 else 0)

    diff = bbox_a[1] - bbox_b[1]
    return -1 if diff < 0 else (1 if diff > 0 else 0)


def agg_prediction(result: PredictionResult, thresh: float) -> list:
    """Aggregate predictions by merging overlapping bounding boxes.

    Args:
        result: Prediction result object containing detections.
        thresh: Threshold for bounding box overlap merging.

    Returns:
        List of aggregated bounding boxes and associated data.
    """
    coord_list = []
    res = result.to_coco_annotations()
    for ann in res:
        current_bbox = ann["bbox"]
        x = current_bbox[0]
        y = current_bbox[1]
        w = current_bbox[2]
        h = current_bbox[3]

        coord_list.append((x, y, w, h))

    def _cmp(a: tuple[Any, ...], b: tuple[Any, ...]) -> int:
        return bbox_sort(a, b, thresh)

    cnts = sorted(coord_list, key=cmp_to_key(_cmp))
    # equal boxes share the first position
    ranks: dict[tuple, int] = {}
    for rank, box in enumerate(cnts):
        ranks.setdefault(box, rank)
    for ann, box in zip(res, coord_list):
        ann["image_id"] = ranks[box]

    return res


def _prefetch_images(image_paths: Iterable[str | Image.Image]) -> Generator[np.ndarray]:
    """Yield each image as an array, reading the next one in a background thread."""

    def read(image_path: str | Image.Image) -> np.ndarray:
        return read_image_as_pil(image_path, return_arr=True)

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        pending = None
        for image_path in image_paths:
            future = pool.submit(read, image_path)
            if pending is not None:
                yield pending.result()
            pending = future
        if pending is not None:
            yield pending.result()
    finally:
        # do not wait for a read that is no longer needed when the loop stops early
        pool.shutdown(wait=False, cancel_futures=True)


def _save_visual(image: np.ndarray, video_writer: cv2.VideoWriter | None, **options: Any) -> np.ndarray:
    """Draw the predictions on a copy of the image and save it, or add it to the video."""
    visual = visualize_object_predictions(image, **options)["image"]
    if video_writer is not None:
        video_writer.write(cv2.cvtColor(visual, cv2.COLOR_RGB2BGR))
    return visual


def predict(
    detection_model: DetectionModel | None = None,
    model_type: str = "ultralytics",
    model_path: str | None = None,
    model_config_path: str | None = None,
    model_confidence_threshold: float = 0.25,
    model_device: str | None = None,
    model_category_mapping: dict | None = None,
    model_category_remapping: dict | None = None,
    source: str | None = None,
    no_standard_prediction: bool = False,
    no_sliced_prediction: bool = False,
    image_size: int | None = None,
    slice_height: int | None = None,
    slice_width: int | None = None,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
    postprocess_type: str = "GREEDYNMM",
    postprocess_match_metric: str = "IOS",
    postprocess_match_threshold: float = 0.5,
    postprocess_class_agnostic: bool = False,
    novisual: bool = False,
    view_video: bool = False,
    frame_skip_interval: int = 0,
    export_pickle: bool = False,
    export_crop: bool = False,
    dataset_json_path: str | None = None,
    project: str = "runs/predict",
    name: str = "exp",
    visual_bbox_thickness: int | None = None,
    visual_text_size: float | None = None,
    visual_text_thickness: int | None = None,
    visual_hide_labels: bool = False,
    visual_hide_conf: bool = False,
    visual_export_format: str = "png",
    verbose: int = 1,
    return_dict: bool = False,
    force_postprocess_type: bool = False,
    exclude_classes_by_name: list[str] | None = None,
    exclude_classes_by_id: list[int] | None = None,
    progress_bar: bool = False,
    batch_size: int | None = None,
    standard_pred_image_size: int | None = None,
    preset: str | None = None,
    **kwargs: Any,
) -> dict | None:
    """Performs prediction for all present images in given folder.

    Args:
        detection_model: sahi.model.DetectionModel
            Optionally provide custom DetectionModel to be used for inference. When provided,
            model_type, model_path, config_path, model_device, model_category_mapping, image_size
            params will be ignored
        model_type: str
            mmdet for 'MmdetDetectionModel', 'yolov5' for 'Yolov5DetectionModel'.
        model_path: str
            Path for the model weight
        model_config_path: str
            Path for the detection model config file
        model_confidence_threshold: float
            All predictions with score < model_confidence_threshold will be discarded.
        model_device: str
            Torch device, "cpu" or "cuda"
        model_category_mapping: dict
            Mapping from category id (str) to category name (str) e.g. {"1": "pedestrian"}
        model_category_remapping: dict: str to int
            Remap category ids after performing inference. Keys are the model's category ids as strings, values the
            new ids, e.g. {"0": 3}. Category names are kept. Every predicted id needs a key.
        source: str
            Folder directory that contains images or path of the image to be predicted. Also video to be predicted.
        no_standard_prediction: bool
            Dont perform standard prediction. Default: False.
        no_sliced_prediction: bool
            Dont perform sliced prediction. Default: False.
        image_size: int
            Input image size for each inference (image is scaled by preserving asp. rat.).
        slice_height: int
            Height of each slice.  Defaults to ``512``.
        slice_width: int
            Width of each slice.  Defaults to ``512``.
        overlap_height_ratio: float
            Fractional overlap in height of each window (e.g. an overlap of 0.2 for a window
            of size 512 yields an overlap of 102 pixels).
            Default to ``0.2``.
        overlap_width_ratio: float
            Fractional overlap in width of each window (e.g. an overlap of 0.2 for a window
            of size 512 yields an overlap of 102 pixels).
            Default to ``0.2``.
        postprocess_type: str
            Type of the postprocess to be used after sliced inference while merging/eliminating predictions.
            Options are 'NMM', 'GREEDYNMM', 'LSNMS', 'NMS' or 'STITCH'. Default is 'GREEDYNMM'.
        postprocess_match_metric: str
            Metric to be used during object prediction matching after sliced prediction.
            'IOU' for intersection over union, 'IOS' for intersection over smaller area.
        postprocess_match_threshold: float
            Sliced predictions having higher iou than postprocess_match_threshold will be
            postprocessed after sliced prediction.
        postprocess_class_agnostic: bool
            If True, postprocess will ignore category ids.
        novisual: bool
            Dont export predicted video/image visuals.
        view_video: bool
            View result of prediction during video inference.
        frame_skip_interval: int
            If view_video or export_visual is slow, you can process one frames of 3(for exp: --frame_skip_interval=3).
        export_pickle: bool
            Export predictions as .pickle
        export_crop: bool
            Export predictions as cropped images.
        dataset_json_path: str
            If coco file path is provided, detection results will be exported in coco json format.
        project: str
            Save results to project/name.
        name: str
            Save results to project/name.
        visual_bbox_thickness: int, optional
            Line thickness (in pixels) for bounding boxes in exported visualizations.
            If None, a default thickness is chosen based on image size.
        visual_text_size: float, optional
            Font scale/size for label text in exported visualizations. If None, a
            sensible default is used.
        visual_text_thickness: int, optional
            Thickness of text labels. If None, a sensible default is used.
        visual_hide_labels: bool, optional
            If True, class label names won't be shown on the exported visuals.
        visual_hide_conf: bool, optional
            If True, confidence scores won't be shown on the exported visuals.
        visual_export_format: str, optional
            Output image format to use when exporting visuals. Supported values are
            'png' (default) and 'jpg'. Note that 'jpg' uses lossy compression and may
            produce smaller files. This parameter is ignored when `novisual` is True.
            Exported visuals are written under the run directory: `project/name/visuals`
            (and `project/name/visuals_with_gt` when ground-truth overlays are created).
        verbose: int
            0: no print
            1: print slice/prediction durations, number of slices
            2: print model loading/file exporting durations
        return_dict: bool
            If True, returns a dict with 'export_dir' field.
        force_postprocess_type: bool
            If True, keep the chosen type at a confidence below 0.1, where all types except STITCH
            are switched to NMS/IOU otherwise.
        exclude_classes_by_name: Optional[List[str]]
            None: if no classes are excluded
            List[str]: set of classes to exclude using its/their class label name/s
        exclude_classes_by_id: Optional[List[int]]
            None: if no classes are excluded
            List[int]: set of classes to exclude using one or more IDs
        progress_bar: bool
            Whether to show a progress bar. Default is False.
        batch_size: int
            Batch size for processing images. Default is 1.
        standard_pred_image_size: int
            Input size of the standard prediction that is added to the sliced one. Default is image_size.
        preset: str
            Settings for one goal: "balanced", "fast", "precise" or a YAML file. None (default) changes nothing.
            Arguments you pass yourself win.
        **kwargs: Additional keyword arguments passed to the prediction pipeline.
    """
    # assert prediction type
    if no_standard_prediction and no_sliced_prediction:
        raise ValueError("'no_standard_prediction' and 'no_sliced_prediction' cannot be True at the same time.")
    if preset is not None and detection_model is not None:
        raise ValueError("pass 'preset' to AutoDetectionModel.from_pretrained when you load the model yourself")

    # for profiling
    durations_in_seconds = dict()

    # Init export directories
    save_dir = Path(increment_path(Path(project) / name, exist_ok=False))  # increment run
    crop_dir = save_dir / "crops"
    visual_dir = save_dir / "visuals"
    visual_with_gt_dir = save_dir / "visuals_with_gt"
    pickle_dir = save_dir / "pickles"
    if not novisual or export_pickle or export_crop or dataset_json_path is not None:
        save_dir.mkdir(parents=True, exist_ok=True)  # make dir

    # Init image iterator
    # TODO: rewrite this as iterator class as in https://github.com/ultralytics/yolov5/blob/d059d1da03aee9a3c0059895aa4c7c14b7f25a9e/utils/datasets.py#L178
    source_is_video = False
    num_frames = None
    image_iterator: list[str] | Generator[Image.Image]
    if dataset_json_path and source:
        coco: Coco = Coco.from_coco_dict_or_path(dataset_json_path)
        image_iterator = [str(Path(source) / Path(coco_image.file_name)) for coco_image in coco.images]
        coco_json = []
    elif source and os.path.isdir(source):
        # list_files matches substrings, which also finds sidecar files such as "a.tif.aux.xml"
        image_iterator = [
            image_path
            for image_path in list_files(directory=source, contains=IMAGE_EXTENSIONS, verbose=verbose)
            if Path(image_path).suffix.lower() in IMAGE_EXTENSIONS
        ]
    elif source and Path(source).suffix.lower() in VIDEO_EXTENSIONS:
        source_is_video = True
        read_video_frame, output_video_writer, video_file_name, num_frames = get_video_reader(
            source, str(save_dir), frame_skip_interval, not novisual, view_video
        )
        image_iterator = read_video_frame
    elif source:
        image_iterator = [source]
    else:
        logger.error("No valid input given to predict function")
        return None

    # init model instance
    time_start = time.time()
    if detection_model is None:
        detection_model = AutoDetectionModel.from_pretrained(
            model_type=model_type,
            model_path=model_path,
            config_path=model_config_path,
            confidence_threshold=model_confidence_threshold,
            device=model_device,
            category_mapping=model_category_mapping,
            category_remapping=model_category_remapping,
            load_at_init=False,
            image_size=image_size,
            preset=preset,
            **kwargs,
        )
        detection_model.load_model()
    slice_height = _first_given(slice_height, detection_model.preset.get("slice_height"), 512)
    slice_width = _first_given(slice_width, detection_model.preset.get("slice_width"), 512)
    time_end = time.time() - time_start
    durations_in_seconds["model_load"] = time_end

    # iterate over source images
    durations_in_seconds["prediction"] = 0
    durations_in_seconds["slice"] = 0
    durations_in_seconds["export_files"] = 0

    input_type_str = "video frames" if source_is_video else "images"
    export_names: set[tuple[Path, str]] = set()
    # read the next image from disk while the current one is predicted
    prefetched_images = None
    if isinstance(image_iterator, list) and len(image_iterator) > 1:
        prefetched_images = _prefetch_images(image_iterator)
    # visuals are saved while the next image is predicted, a video uses one worker to keep its frames in order
    visual_pool = ThreadPoolExecutor(1 if source_is_video else MAX_PENDING_VISUALS)
    pending_visuals: list[Future] = []
    for ind, image_path in enumerate(
        progress(image_iterator, f"Performing inference on {input_type_str}", total=num_frames)
    ):
        # Source is an image: Iterating over Image objects
        if source and source_is_video:
            video_name = Path(source).stem
            relative_filepath = video_name + "_frame_" + str(ind)
        elif isinstance(image_path, Image.Image):
            raise RuntimeError("Source is not a video, but image is still an Image object ")
        # preserve source folder structure in export
        elif source and os.path.isdir(source):
            # strip the source prefix as path parts, the folder name can also occur in a file name
            try:
                relative_filepath = str(Path(image_path).relative_to(source))
            except ValueError:  # the image is not inside source, e.g. an absolute file_name in the dataset json
                relative_filepath = Path(image_path).name
        else:  # no process if source is single file
            relative_filepath = Path(image_path).name

        # images that differ only in their suffix would overwrite each other's exports
        export_dir = Path(relative_filepath).parent
        image_stem = Path(relative_filepath).name if source_is_video else Path(relative_filepath).stem
        filename_without_extension = image_stem
        name_increment = 2
        while (export_dir, filename_without_extension) in export_names:
            filename_without_extension = f"{image_stem}_{name_increment}"
            name_increment += 1
        export_names.add((export_dir, filename_without_extension))
        if filename_without_extension != image_stem:
            logger.warning(
                f"'{image_stem}' is taken, exporting '{relative_filepath}' as '{filename_without_extension}'"
            )

        # load image as an array once, slicing and the exports below all use it
        if prefetched_images is not None:
            image_as_arr = next(prefetched_images)
        else:
            image_as_arr = read_image_as_pil(image_path, return_arr=True)

        # perform prediction
        if not no_sliced_prediction:
            # get sliced prediction
            prediction_result = get_sliced_prediction(
                image=image_as_arr,
                detection_model=detection_model,
                slice_height=slice_height,
                slice_width=slice_width,
                overlap_height_ratio=overlap_height_ratio,
                overlap_width_ratio=overlap_width_ratio,
                perform_standard_pred=False if no_standard_prediction else None,
                postprocess_type=postprocess_type,
                postprocess_match_metric=postprocess_match_metric,
                postprocess_match_threshold=postprocess_match_threshold,
                postprocess_class_agnostic=postprocess_class_agnostic,
                verbose=1 if verbose else 0,
                exclude_classes_by_name=exclude_classes_by_name,
                exclude_classes_by_id=exclude_classes_by_id,
                progress_bar=progress_bar,
                batch_size=batch_size,
                standard_pred_image_size=standard_pred_image_size,
                force_postprocess_type=force_postprocess_type,
            )
            object_prediction_list = prediction_result.object_prediction_list
            if prediction_result.durations_in_seconds:
                durations_in_seconds["slice"] += prediction_result.durations_in_seconds["slice"]
        else:
            # get standard prediction
            prediction_result = get_prediction(
                image=image_as_arr,
                detection_model=detection_model,
                shift_amount=[0, 0],
                full_shape=None,
                postprocess=None,
                verbose=0,
                exclude_classes_by_name=exclude_classes_by_name,
                exclude_classes_by_id=exclude_classes_by_id,
            )
            object_prediction_list = prediction_result.object_prediction_list

        durations_in_seconds["prediction"] += prediction_result.durations_in_seconds["prediction"]
        # Show prediction time
        if verbose:
            write("Prediction time is: {:.2f} ms".format(prediction_result.durations_in_seconds["prediction"] * 1000))

        if dataset_json_path:
            if source_is_video is True:
                raise NotImplementedError("Video input type not supported with coco formatted dataset json")

            # append predictions in coco format
            for object_prediction in object_prediction_list:
                coco_prediction = object_prediction.to_coco_prediction()
                image_id = coco.images[ind].id
                if image_id is not None:
                    coco_prediction.image_id = image_id
                coco_prediction_json = coco_prediction.json
                if coco_prediction_json["bbox"]:
                    coco_json.append(coco_prediction_json)
            if not novisual:
                # convert ground truth annotations to object_prediction_list
                coco_image: CocoImage = coco.images[ind]
                object_prediction_gt_list: list[ObjectAnnotation] = []
                for coco_annotation in coco_image.annotations:
                    coco_annotation_dict = coco_annotation.json
                    if not coco_annotation_dict["bbox"]:
                        continue
                    category_name = coco_annotation.category_name
                    full_shape = [coco_image.height, coco_image.width]
                    object_prediction_gt = ObjectPrediction.from_coco_annotation_dict(
                        annotation_dict=coco_annotation_dict, category_name=category_name, full_shape=full_shape
                    )
                    object_prediction_gt_list.append(object_prediction_gt)
                # export visualizations with ground truths
                output_dir = str(visual_with_gt_dir / Path(relative_filepath).parent)
                color = (0, 255, 0)  # original annotations in green
                result = visualize_object_predictions(
                    image_as_arr,
                    object_prediction_list=object_prediction_gt_list,
                    rect_th=visual_bbox_thickness,
                    text_size=visual_text_size,
                    text_th=visual_text_thickness,
                    color=color,
                    hide_labels=visual_hide_labels,
                    hide_conf=visual_hide_conf,
                    output_dir=None,
                    file_name=None,
                    export_format=None,
                )
                color = (255, 0, 0)  # model predictions in red
                _ = visualize_object_predictions(
                    result["image"],
                    object_prediction_list=object_prediction_list,
                    rect_th=visual_bbox_thickness,
                    text_size=visual_text_size,
                    text_th=visual_text_thickness,
                    color=color,
                    hide_labels=visual_hide_labels,
                    hide_conf=visual_hide_conf,
                    output_dir=output_dir,
                    file_name=filename_without_extension,
                    export_format=visual_export_format,
                )

        time_start = time.time()
        # export prediction boxes
        if export_crop:
            output_dir = str(crop_dir / Path(relative_filepath).parent)
            crop_object_predictions(
                image=image_as_arr,
                object_prediction_list=object_prediction_list,
                output_dir=output_dir,
                file_name=filename_without_extension,
                export_format=visual_export_format,
            )
        # export prediction list as pickle
        if export_pickle:
            save_path = str(pickle_dir / Path(relative_filepath).parent / (filename_without_extension + ".pickle"))
            save_pickle(data=object_prediction_list, save_path=save_path)

        # export visualization
        if not novisual or view_video:
            output_dir = str(visual_dir / Path(relative_filepath).parent)
            while len(pending_visuals) >= max(
                1, min(MAX_PENDING_VISUALS, MAX_PENDING_IMAGE_BYTES // image_as_arr.nbytes)
            ):
                pending_visuals.pop(0).result()
            visual = visual_pool.submit(
                _save_visual,
                image_as_arr,
                output_video_writer if source_is_video else None,
                object_prediction_list=object_prediction_list,
                rect_th=visual_bbox_thickness,
                text_size=visual_text_size,
                text_th=visual_text_thickness,
                hide_labels=visual_hide_labels,
                hide_conf=visual_hide_conf,
                output_dir=output_dir if not source_is_video else None,
                file_name=filename_without_extension,
                export_format=visual_export_format,
            )
            pending_visuals.append(visual)

        # render video inference
        if view_video:
            cv2.imshow(f"Prediction of {video_file_name!s}", visual.result())
            cv2.waitKey(1)

        durations_in_seconds["export_files"] += time.time() - time_start

    time_start = time.time()
    for visual in pending_visuals:
        visual.result()
    visual_pool.shutdown()
    durations_in_seconds["export_files"] += time.time() - time_start

    # the exported video is only complete once its writer is closed
    if source_is_video and output_video_writer is not None:
        output_video_writer.release()

    # export coco results
    if dataset_json_path:
        save_path = str(save_dir / "result.json")
        save_json(coco_json, save_path)

    if not novisual or export_pickle or export_crop or dataset_json_path is not None:
        print(f"Prediction results are successfully exported to {save_dir}")

    # print prediction duration
    if verbose == 2:
        print(
            "Model loaded in",
            durations_in_seconds["model_load"],
            "seconds.",
        )
        print(
            "Slicing performed in",
            durations_in_seconds["slice"],
            "seconds.",
        )
        print(
            "Prediction performed in",
            durations_in_seconds["prediction"],
            "seconds.",
        )
        if not novisual:
            print(
                "Exporting performed in",
                durations_in_seconds["export_files"],
                "seconds.",
            )

    if return_dict:
        return {"export_dir": save_dir}
    return None


def predict_fiftyone(  # pragma: no cover, needs a local FiftyOne app and MongoDB, test by hand
    model_type: str = "mmdet",
    model_path: str | None = None,
    model_config_path: str | None = None,
    model_confidence_threshold: float = 0.25,
    model_device: str | None = None,
    model_category_mapping: dict | None = None,
    model_category_remapping: dict | None = None,
    dataset_json_path: str = "",
    image_dir: str = "",
    no_standard_prediction: bool = False,
    no_sliced_prediction: bool = False,
    image_size: int | None = None,
    slice_height: int = 256,
    slice_width: int = 256,
    overlap_height_ratio: float = 0.2,
    overlap_width_ratio: float = 0.2,
    postprocess_type: str = "GREEDYNMM",
    postprocess_match_metric: str = "IOS",
    postprocess_match_threshold: float = 0.5,
    postprocess_class_agnostic: bool = False,
    verbose: int = 1,
    exclude_classes_by_name: list[str] | None = None,
    exclude_classes_by_id: list[int] | None = None,
    progress_bar: bool = False,
    batch_size: int = 1,
) -> None:
    """Performs prediction for all present images in given folder.

    Args:
        model_type: str
            mmdet for 'MmdetDetectionModel', 'yolov5' for 'Yolov5DetectionModel'.
        model_path: str
            Path for the model weight
        model_config_path: str
            Path for the detection model config file
        model_confidence_threshold: float
            All predictions with score < model_confidence_threshold will be discarded.
        model_device: str
            Torch device, "cpu" or "cuda"
        model_category_mapping: dict
            Mapping from category id (str) to category name (str) e.g. {"1": "pedestrian"}
        model_category_remapping: dict: str to int
            Remap category ids after performing inference. Keys are the model's category ids as strings, values the
            new ids, e.g. {"0": 3}. Category names are kept. Every predicted id needs a key.
        dataset_json_path: str
            If coco file path is provided, detection results will be exported in coco json format.
        image_dir: str
            Folder directory that contains images or path of the image to be predicted.
        no_standard_prediction: bool
            Dont perform standard prediction. Default: False.
        no_sliced_prediction: bool
            Dont perform sliced prediction. Default: False.
        image_size: int
            Input image size for each inference (image is scaled by preserving asp. rat.).
        slice_height: int
            Height of each slice.  Defaults to ``256``.
        slice_width: int
            Width of each slice.  Defaults to ``256``.
        overlap_height_ratio: float
            Fractional overlap in height of each window (e.g. an overlap of 0.2 for a window
            of size 256 yields an overlap of 51 pixels).
            Default to ``0.2``.
        overlap_width_ratio: float
            Fractional overlap in width of each window (e.g. an overlap of 0.2 for a window
            of size 256 yields an overlap of 51 pixels).
            Default to ``0.2``.
        postprocess_type: str
            Type of the postprocess to be used after sliced inference while merging/eliminating predictions.
            Options are 'NMM', 'GREEDYNMM', 'NMS' or 'STITCH'. Default is 'GREEDYNMM'.
        postprocess_match_metric: str
            Metric to be used during object prediction matching after sliced prediction.
            'IOU' for intersection over union, 'IOS' for intersection over smaller area.
        postprocess_match_metric: str
            Metric to be used during object prediction matching after sliced prediction.
            'IOU' for intersection over union, 'IOS' for intersection over smaller area.
        postprocess_match_threshold: float
            Sliced predictions having higher iou than postprocess_match_threshold will be
            postprocessed after sliced prediction.
        postprocess_class_agnostic: bool
            If True, postprocess will ignore category ids.
        verbose: int
            0: no print
            1: print slice/prediction durations, number of slices, model loading/file exporting durations
        exclude_classes_by_name: Optional[List[str]]
            None: if no classes are excluded
            List[str]: set of classes to exclude using its/their class label name/s
        exclude_classes_by_id: Optional[List[int]]
            None: if no classes are excluded
            List[int]: set of classes to exclude using one or more IDs
        progress_bar: bool
            Whether to show progress bar for slice processing. Default: False.
        batch_size: int
            Batch size for processing images. Default is 1.
    """
    check_requirements(["fiftyone"])

    from sahi.utils.fiftyone import create_fiftyone_dataset_from_coco_file, fo

    # assert prediction type
    if no_standard_prediction and no_sliced_prediction:
        raise ValueError("'no_standard_pred' and 'no_sliced_prediction' cannot be True at the same time.")
    # for profiling
    durations_in_seconds = dict()

    dataset = create_fiftyone_dataset_from_coco_file(image_dir, dataset_json_path)

    # init model instance
    time_start = time.time()
    detection_model = AutoDetectionModel.from_pretrained(
        model_type=model_type,
        model_path=model_path,
        config_path=model_config_path,
        confidence_threshold=model_confidence_threshold,
        device=model_device,
        category_mapping=model_category_mapping,
        category_remapping=model_category_remapping,
        load_at_init=False,
        image_size=image_size,
    )
    detection_model.load_model()
    time_end = time.time() - time_start
    durations_in_seconds["model_load"] = time_end

    # iterate over source images
    durations_in_seconds["prediction"] = 0
    durations_in_seconds["slice"] = 0
    # Add predictions to samples
    with fo.ProgressBar() as pb:
        for sample in pb(dataset):
            # perform prediction
            if not no_sliced_prediction:
                # get sliced prediction
                prediction_result = get_sliced_prediction(
                    image=sample.filepath,
                    detection_model=detection_model,
                    slice_height=slice_height,
                    slice_width=slice_width,
                    overlap_height_ratio=overlap_height_ratio,
                    overlap_width_ratio=overlap_width_ratio,
                    perform_standard_pred=not no_standard_prediction,
                    postprocess_type=postprocess_type,
                    postprocess_match_threshold=postprocess_match_threshold,
                    postprocess_match_metric=postprocess_match_metric,
                    postprocess_class_agnostic=postprocess_class_agnostic,
                    verbose=verbose,
                    exclude_classes_by_name=exclude_classes_by_name,
                    exclude_classes_by_id=exclude_classes_by_id,
                    progress_bar=progress_bar,
                    batch_size=batch_size,
                )
                durations_in_seconds["slice"] += prediction_result.durations_in_seconds["slice"]
            else:
                # get standard prediction
                prediction_result = get_prediction(
                    image=sample.filepath,
                    detection_model=detection_model,
                    shift_amount=[0, 0],
                    full_shape=None,
                    postprocess=None,
                    verbose=0,
                    exclude_classes_by_name=exclude_classes_by_name,
                    exclude_classes_by_id=exclude_classes_by_id,
                )
            durations_in_seconds["prediction"] += prediction_result.durations_in_seconds["prediction"]

            # Save predictions to dataset
            sample[model_type] = fo.Detections(detections=prediction_result.to_fiftyone_detections())
            sample.save()

    # print prediction duration
    if verbose == 1:
        print(
            "Model loaded in",
            durations_in_seconds["model_load"],
            "seconds.",
        )
        print(
            "Slicing performed in",
            durations_in_seconds["slice"],
            "seconds.",
        )
        print(
            "Prediction performed in",
            durations_in_seconds["prediction"],
            "seconds.",
        )

    # visualize results
    session = fo.launch_app()  # pyright: ignore[reportArgumentType]
    session.dataset = dataset
    # Evaluate the predictions
    results = dataset.evaluate_detections(
        model_type,
        gt_field="gt_detections",
        eval_key="eval",
        iou=postprocess_match_threshold,
        compute_mAP=True,
    )
    # Get the 10 most common classes in the dataset
    counts = dataset.count_values("gt_detections.detections.label")
    classes_top10 = sorted(counts, key=counts.get, reverse=True)[:10]
    # Print a classification report for the top-10 classes
    results.print_report(classes=classes_top10)
    # Load the view on which we ran the `eval` evaluation
    eval_view = dataset.load_evaluation_view("eval")
    # Show samples with most false positives
    session.view = eval_view.sort_by("eval_fp", reverse=True)
    while 1:
        time.sleep(3)
