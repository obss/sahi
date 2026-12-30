"""Utilities for postprocessing object predictions."""

import math
from collections.abc import Sequence
from typing import Any, Protocol, TypeGuard

import numpy as np

from sahi.annotation import BoundingBox, Category, Mask
from sahi.prediction import ObjectPrediction
from sahi.utils.cv import get_bool_mask_from_coco_segmentation, get_coco_segmentation_from_bool_mask
from sahi.utils.import_utils import is_available
from sahi.utils.polygon import clean_polygons, polygon_bounds


class _SupportsToList(Protocol):
    """Protocol for tensor-like objects that can be converted to a list."""

    def tolist(self) -> Any:
        """Return the object as a (nested) Python list."""
        ...


def _is_tensor_like(obj: object) -> TypeGuard[_SupportsToList]:
    """Check if an object is a torch Tensor or numpy array (without importing torch)."""
    return isinstance(obj, np.ndarray) or (hasattr(obj, "tolist") and not isinstance(obj, (int, float, list, tuple)))


class ObjectPredictionList(Sequence):
    """Sequence wrapper around a list of ObjectPrediction instances.

    Provides indexing by int, list, or tensor-like objects, and conversion
    to numpy arrays or torch tensors for batch postprocessing operations.

    Args:
        prediction_list: List of ObjectPrediction instances to wrap.
    """

    def __init__(self, prediction_list: list) -> None:
        """Initialize with a list of object predictions.

        Args:
            prediction_list: List of ObjectPrediction instances.
        """
        self.list: list[ObjectPrediction] = prediction_list
        super().__init__()

    def __getitem__(self, i: int | list[int] | tuple[int, ...] | object) -> "ObjectPredictionList":
        """Retrieve predictions by index, list of indices, or tensor-like.

        Args:
            i: An integer index, list/tuple of indices, or tensor-like
                object convertible via ``.tolist()``.

        Returns:
            A new ObjectPredictionList containing the selected predictions.
        """
        if _is_tensor_like(i):
            i = i.tolist()
        if isinstance(i, int):
            return ObjectPredictionList([self.list[i]])
        elif isinstance(i, (tuple, list)):
            accessed_mapping = map(self.list.__getitem__, i)
            return ObjectPredictionList(list(accessed_mapping))
        else:
            raise NotImplementedError(f"{type(i)}")

    def __setitem__(
        self,
        i: int | list[int] | tuple[int, ...] | object,
        elem: "ObjectPrediction | ObjectPredictionList | list[ObjectPrediction]",
    ) -> None:
        """Set predictions at the given index or indices.

        Args:
            i: An integer index, list/tuple of indices, or tensor-like.
            elem: An ObjectPrediction, ObjectPredictionList, or list of
                ObjectPrediction instances to assign.
        """
        if _is_tensor_like(i):
            i = i.tolist()
        if isinstance(i, int):
            if isinstance(elem, ObjectPrediction):
                self.list[i] = elem
            else:
                raise ValueError("Single index requires ObjectPrediction value")
        elif isinstance(i, (tuple, list)):
            if isinstance(elem, ObjectPredictionList):
                elem_len = len(elem.list)
                for ind, el in enumerate(elem.list):
                    self.list[i[ind]] = el
            elif isinstance(elem, ObjectPrediction):
                raise ValueError("Single prediction value cannot be used with multiple indices")
            else:
                elem_len = len(elem)
                for ind, el in enumerate(elem):
                    self.list[i[ind]] = el
            if len(i) != elem_len:
                raise ValueError()
        else:
            raise NotImplementedError(f"{type(i)}")

    def __len__(self) -> int:
        """Return the number of predictions in this list."""
        return len(self.list)

    def __str__(self) -> str:
        """Return string representation of the prediction list."""
        return str(self.list)

    def extend(self, object_prediction_list: "ObjectPredictionList") -> None:
        """Extend this list with predictions from another ObjectPredictionList.

        Args:
            object_prediction_list: The list whose predictions to append.
        """
        self.list.extend(object_prediction_list.list)

    def totensor(self) -> object:
        """Convert to torch.Tensor. Requires torch to be installed."""
        return object_prediction_list_to_torch(self)

    def tonumpy(self) -> np.ndarray:
        """Convert to a numpy array of shape (N, 6).

        Returns:
            np.ndarray with columns [x1, y1, x2, y2, score, category_id].
        """
        return object_prediction_list_to_numpy(self)

    def tolist(self) -> ObjectPrediction | list[ObjectPrediction]:
        """Unwrap to a single ObjectPrediction or a list.

        Returns:
            A single ObjectPrediction if the list has one element,
            otherwise the full list of ObjectPrediction instances.
        """
        if len(self.list) == 1:
            return self.list[0]
        else:
            return self.list


def object_prediction_list_to_torch(object_prediction_list: ObjectPredictionList | list[ObjectPrediction]) -> object:
    """Convert to torch.Tensor. Requires torch to be installed.

    Returns:
        torch.Tensor of size N x [x1, y1, x2, y2, score, category_id]
    """
    if not is_available("torch"):
        raise ImportError("torch is required for totensor(). Install it with: pip install sahi[torch]")
    import torch

    return torch.from_numpy(object_prediction_list_to_numpy(object_prediction_list))


def object_prediction_list_to_numpy(
    object_prediction_list: ObjectPredictionList | list[ObjectPrediction],
) -> np.ndarray:
    """Convert an ObjectPredictionList or list of ObjectPrediction to a numpy array.

    Args:
        object_prediction_list: The predictions to convert.

    Returns:
        np.ndarray of shape (N, 6) with columns
        [x1, y1, x2, y2, score, category_id].
    """
    preds = (
        object_prediction_list.list
        if isinstance(object_prediction_list, ObjectPredictionList)
        else object_prediction_list
    )
    if not preds:
        return np.empty((0, 6), dtype=np.float32)
    return np.array(
        [[*p.bbox.box, p.score.value, p.category.id] for p in preds],
        dtype=np.float32,
    )


def calculate_box_union(
    box1: list[int] | list[float] | np.ndarray, box2: list[int] | list[float] | np.ndarray
) -> list[int]:
    """Compute the smallest bounding box enclosing both input boxes.

    Args:
        box1: First box as [x1, y1, x2, y2].
        box2: Second box as [x1, y1, x2, y2].

    Returns:
        The union bounding box as [x1, y1, x2, y2].
    """
    box1 = np.array(box1)
    box2 = np.array(box2)
    left_top = np.minimum(box1[:2], box2[:2])
    right_bottom = np.maximum(box1[2:], box2[2:])
    return list(np.concatenate((left_top, right_bottom)))


def calculate_area(box: list[int] | list[float] | np.ndarray) -> float:
    """Compute the area of an axis-aligned bounding box.

    Args:
        box: Bounding box as [x1, y1, x2, y2].

    Returns:
        The area of the box (width * height).
    """
    x1, y1, x2, y2 = np.asarray(box).tolist()  # Python numbers can not overflow like uint8 or uint16
    return (x2 - x1) * (y2 - y1)


def calculate_intersection_area(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute the intersection area of two axis-aligned bounding boxes.

    Args:
        box1: First box as np.array([x1, y1, x2, y2]).
        box2: Second box as np.array([x1, y1, x2, y2]).

    Returns:
        The area of the intersection region, or 0 if the boxes do not
        overlap.
    """
    left, top = np.maximum(box1[:2], box2[:2]).tolist()
    right, bottom = np.minimum(box1[2:], box2[2:]).tolist()
    return max(right - left, 0) * max(bottom - top, 0)


def calculate_bbox_iou(pred1: ObjectPrediction, pred2: ObjectPrediction) -> float:
    """Compute Intersection over Union (IoU) between two predictions.

    Args:
        pred1: First object prediction.
        pred2: Second object prediction.

    Returns:
        The IoU value in [0, 1].
    """
    box1 = np.array(pred1.bbox.to_xyxy())
    box2 = np.array(pred2.bbox.to_xyxy())
    area1 = calculate_area(box1)
    area2 = calculate_area(box2)
    intersect = calculate_intersection_area(box1, box2)
    union = area1 + area2 - intersect
    return intersect / union if union > 0 else 0.0


def calculate_bbox_ios(pred1: ObjectPrediction, pred2: ObjectPrediction) -> float:
    """Compute Intersection over Smaller (IoS) between two predictions.

    Args:
        pred1: First object prediction.
        pred2: Second object prediction.

    Returns:
        The IoS value in [0, 1], where the denominator is the area of
        the smaller bounding box.
    """
    box1 = np.array(pred1.bbox.to_xyxy())
    box2 = np.array(pred2.bbox.to_xyxy())
    area1 = calculate_area(box1)
    area2 = calculate_area(box2)
    intersect = calculate_intersection_area(box1, box2)
    smaller_area = np.minimum(area1, area2)
    return intersect / smaller_area if smaller_area > 0 else 0.0


def has_match(
    pred1: ObjectPrediction, pred2: ObjectPrediction, match_type: str = "IOU", match_threshold: float = 0.5
) -> bool:
    """Check whether two predictions overlap at or above the given threshold.

    Args:
        pred1: First object prediction.
        pred2: Second object prediction.
        match_type: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum overlap to count as a match.

    Returns:
        True if the overlap is at least match_threshold.

    Raises:
        ValueError: If match_type is not "IOU" or "IOS".
    """
    if match_type == "IOU":
        threshold_condition = calculate_bbox_iou(pred1, pred2) >= match_threshold
    elif match_type == "IOS":
        threshold_condition = calculate_bbox_ios(pred1, pred2) >= match_threshold
    else:
        raise ValueError()
    return threshold_condition


def get_merged_mask(pred1: ObjectPrediction, pred2: ObjectPrediction) -> Mask:
    """Compute the union of two prediction masks.

    Args:
        pred1: First object prediction with a valid mask.
        pred2: Second object prediction with a valid mask.

    Returns:
        A new Mask representing the geometric union of both masks.
    """
    mask1 = pred1.mask
    mask2 = pred2.mask

    if mask1 is None or mask2 is None:
        raise ValueError("Both predictions must have masks to merge them")

    return Mask(
        segmentation=_merge_polygons(clean_polygons(mask1.segmentation), clean_polygons(mask2.segmentation)),
        full_shape=mask1.full_shape,
        shift_amount=mask1.shift_amount,
    )


def _merge_polygons(polygons1: list[list[float]], polygons2: list[list[float]]) -> list[list[float]]:
    """Return the outline of the pixels covered by either shape."""
    if not polygons1 or not polygons2:
        return polygons1 or polygons2
    xmin1, ymin1, xmax1, ymax1 = polygon_bounds(polygons1)
    xmin2, ymin2, xmax2, ymax2 = polygon_bounds(polygons2)
    if xmax1 < xmin2 or xmax2 < xmin1 or ymax1 < ymin2 or ymax2 < ymin1:
        return polygons1 + polygons2

    # only the area around both shapes is drawn, not the full image
    left, top = math.floor(min(xmin1, xmin2)), math.floor(min(ymin1, ymin2))
    width, height = math.ceil(max(xmax1, xmax2)) - left, math.ceil(max(ymax1, ymax2)) - top
    offset = np.array([left, top])
    covered = np.zeros((height, width), dtype=bool)
    for polygons in (polygons1, polygons2):
        moved = [(np.reshape(polygon, (-1, 2)) - offset).ravel().tolist() for polygon in polygons]
        covered |= get_bool_mask_from_coco_segmentation(moved, width=width, height=height)
    outline = get_coco_segmentation_from_bool_mask(covered)
    if not outline:
        # too thin to cover the center of a pixel
        return polygons1 + polygons2
    return [(np.reshape(polygon, (-1, 2)) + offset).ravel().tolist() for polygon in outline]


def get_merged_score(
    pred1: ObjectPrediction,
    pred2: ObjectPrediction,
) -> float:
    """Return the higher confidence score from two predictions.

    Args:
        pred1: First object prediction.
        pred2: Second object prediction.

    Returns:
        The maximum score value.
    """
    scores: list[float] = [pred.score.value for pred in (pred1, pred2)]
    return max(scores)


def get_merged_bbox(pred1: ObjectPrediction, pred2: ObjectPrediction) -> BoundingBox:
    """Compute the union bounding box of two predictions.

    Args:
        pred1: First object prediction.
        pred2: Second object prediction.

    Returns:
        A BoundingBox enclosing both input bounding boxes.
    """
    box1: list[float] = pred1.bbox.to_xyxy()
    box2: list[float] = pred2.bbox.to_xyxy()
    bbox = BoundingBox(box=calculate_box_union(box1, box2))
    return bbox


def get_merged_category(pred1: ObjectPrediction, pred2: ObjectPrediction) -> Category:
    """Return the category of the higher-scored prediction.

    Args:
        pred1: First object prediction.
        pred2: Second object prediction.

    Returns:
        The Category from whichever prediction has the higher score.
    """
    if pred1.score.value > pred2.score.value:
        return pred1.category
    else:
        return pred2.category


def merge_object_prediction_pair(
    pred1: ObjectPrediction,
    pred2: ObjectPrediction,
) -> ObjectPrediction:
    """Merge two overlapping predictions into a single prediction.

    Combines bounding boxes (union), masks (geometric union), scores
    (maximum), and categories (from the higher-scored prediction).

    Args:
        pred1: First object prediction.
        pred2: Second object prediction.

    Returns:
        A new ObjectPrediction with merged attributes.
    """
    shift_amount = list(pred1.bbox.shift_amount)
    merged_bbox: BoundingBox = get_merged_bbox(pred1, pred2)
    merged_score: float = get_merged_score(pred1, pred2)
    merged_category: Category = get_merged_category(pred1, pred2)
    if pred1.mask and pred2.mask:
        merged_mask: Mask = get_merged_mask(pred1, pred2)
        segmentation = merged_mask.segmentation
        full_shape = merged_mask.full_shape
    else:
        segmentation = None
        full_shape = None
    merged = ObjectPrediction(
        bbox=merged_bbox.to_xyxy(),
        score=merged_score,
        category_id=merged_category.id,
        category_name=merged_category.name,
        segmentation=segmentation,
        shift_amount=shift_amount,
        full_shape=full_shape,
    )
    # a side of the merged box ends at a slice border when a box that reaches that far is cut there,
    # STITCH needs this to join the next piece when an early merge already joined some (merge_buffer_length)
    left, top, right, bottom = (
        any(pred.cut_sides[side] and pred.bbox.box[side] == merged_bbox.box[side] for pred in (pred1, pred2))
        for side in range(4)
    )
    merged.cut_sides = (left, top, right, bottom)
    return merged
