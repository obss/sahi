"""Postprocessing strategies for combining predictions from sliced inference."""

import importlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from typing import Any, overload

import numpy as np

from sahi.logger import logger
from sahi.postprocess._numpy_backend import _score_tiebreak_order, matches_all_pairs
from sahi.postprocess._sparse_backend import _overlapping_pairs, _safe_ratio
from sahi.postprocess.backends import disable_auto_numba, resolve_backend, resolve_operation_backend
from sahi.postprocess.utils import (
    ObjectPredictionList,
    merge_object_prediction_pair,
    object_prediction_list_to_numpy,
)
from sahi.prediction import ObjectPrediction
from sahi.utils.polygon import polygon_areas

# ---------------------------------------------------------------------------
# Backend dispatch
# ---------------------------------------------------------------------------

_BACKEND_MODULE_MAP = {
    "numpy": "sahi.postprocess._numpy_backend",
    "numba": "sahi.postprocess._numba_backend",
    "torchvision": "sahi.postprocess._torchvision_backend",
}

_FUNC_NAME_MAP = {
    "nms": {"numpy": "nms_numpy", "numba": "nms_numba", "torchvision": "nms_torchvision"},
    "greedy_nmm": {"numpy": "greedy_nmm_numpy", "numba": "greedy_nmm_numba", "torchvision": "greedy_nmm_torchvision"},
    "nmm": {"numpy": "nmm_numpy", "numba": "nmm_numba", "torchvision": "nmm_torchvision"},
}

_dispatch_cache: dict[tuple[str, str], Callable[..., Any]] = {}

VALID_MATCH_METRICS = ("IOU", "IOS")


def _validate_match_metric(match_metric: str) -> str:
    """Return the upper case match metric, or raise for an unknown one.

    Every backend branches on ``match_metric == "IOU"`` and computes IOS
    otherwise, so "iou" or a typo would quietly switch to IOS. Case and
    surrounding spaces are ignored, anything else raises.
    """
    normalized = str(match_metric).strip().upper()
    if normalized not in VALID_MATCH_METRICS:
        raise ValueError(f"Unknown match_metric {match_metric!r}. Choose from {VALID_MATCH_METRICS}")
    return normalized


def _dispatch(func_type: str, match_metric: str, num_predictions: int) -> Callable[..., Any]:
    """Resolve and return the backend-specific function for a given operation type.

    Uses a two-level lookup table: first maps the requested backend name
    (e.g. "numpy") to its module path, then maps the operation type
    (e.g. "nms") to the concrete function name within that module.
    Results are cached per (backend, func_type) pair and invalidated
    when the backend changes.

    Args:
        func_type: The operation type to dispatch. One of "nms",
            "greedy_nmm", or "nmm".
        match_metric: The overlap metric, "IOU" or "IOS".
        num_predictions: Number of predictions. With the "auto" backend, the
            metric and the size can change which backend runs the operation.

    Returns:
        The callable backend function for the requested operation.
    """
    backend = resolve_operation_backend(func_type, match_metric, num_predictions)
    key = (backend, func_type)
    cached = _dispatch_cache.get(key)
    if cached is not None:
        return cached
    try:
        module = importlib.import_module(_BACKEND_MODULE_MAP[backend])
    except ImportError:
        fallback = resolve_backend()
        if backend != "numba" or fallback == "numba":
            raise
        # "auto" picked numba for a small input, but it is broken: use the main backend.
        logger.warning(f"numba failed to import, running postprocessing on {fallback} instead")
        disable_auto_numba()
        return _dispatch(func_type, match_metric, num_predictions)
    func_name = _FUNC_NAME_MAP[func_type][backend]
    func = getattr(module, func_name)
    _dispatch_cache[key] = func
    return func


# ---------------------------------------------------------------------------
# Batched (per-category) wrapper -- shared logic for all batched_* functions
# ---------------------------------------------------------------------------


@overload
def _batched_apply(
    predictions: np.ndarray,
    func: Callable[..., list[int]],
    match_metric: str,
    match_threshold: float,
) -> list[int]: ...


@overload
def _batched_apply(
    predictions: np.ndarray,
    func: Callable[..., dict[int, list[int]]],
    match_metric: str,
    match_threshold: float,
) -> dict[int, list[int]]: ...


def _batched_apply(
    predictions: np.ndarray,
    func: Callable[..., Any],
    match_metric: str,
    match_threshold: float,
) -> list[int] | dict[int, list[int]]:
    """Apply a postprocessing function per category and remap indices to global space.

    Works for both suppression functions (returning list[int]) and
    merging functions (returning dict[int, list[int]]).

    Args:
        predictions: Array of shape (N, 6) with columns
            [x1, y1, x2, y2, score, category_id].
        func: The postprocessing function to apply per category (e.g. nms,
            greedy_nmm, nmm).
        match_metric: Metric for overlap computation, "IOU" or "IOS".
        match_threshold: Minimum overlap value to consider a match.

    Returns:
        For NMS-style functions: a list of kept global indices sorted by
        score descending.
        For NMM-style functions: a dict mapping each kept global index to
        a list of merged global indices.
    """
    match_metric = _validate_match_metric(match_metric)
    if len(predictions) == 0:
        return [] if func is nms else {}

    category_ids = predictions[:, 5]
    order = np.argsort(category_ids, kind="stable")
    sorted_cats = category_ids[order]
    groups = np.split(order, np.flatnonzero(sorted_cats[1:] != sorted_cats[:-1]) + 1)

    keep: list[int] | None = None
    merged: dict[int, list[int]] | None = None
    for curr_indices in groups:
        result = func(predictions[curr_indices], match_metric, match_threshold)
        curr_indices_list = curr_indices.tolist()

        if isinstance(result, list):
            if keep is None:
                keep = []
            keep.extend(curr_indices_list[i] for i in result)
        else:
            if merged is None:
                merged = {}
            for local_keep, local_merge_list in result.items():
                merged[curr_indices_list[local_keep]] = [curr_indices_list[m] for m in local_merge_list]

    if keep is not None:
        scores_list = predictions[:, 4].tolist()
        keep.sort(key=scores_list.__getitem__, reverse=True)
        return keep
    return merged if merged is not None else {}


# ---------------------------------------------------------------------------
# Public API -- unchanged signatures
# ---------------------------------------------------------------------------


def nms(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> list[int]:
    """Non-maximum suppression for axis-aligned bounding boxes.

    Dispatches to the resolved backend (numpy, numba, or torchvision).

    Args:
        predictions: Array of shape (N, 6) with columns
            [x1, y1, x2, y2, score, category_id].
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum overlap to suppress a lower-scored box.

    Returns:
        List of indices of the kept predictions, sorted by score descending.

    Raises:
        ValueError: If match_metric is not "IOU" or "IOS" (case insensitive).
    """
    match_metric = _validate_match_metric(match_metric)
    if len(predictions) == 0:
        return []
    if len(predictions) == 1:
        return [0]
    return _dispatch("nms", match_metric, len(predictions))(predictions, match_metric, match_threshold)


def batched_nms(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> list[int]:
    """Apply non-maximum suppression independently per category.

    Args:
        predictions: Array of shape (N, 6) with columns
            [x1, y1, x2, y2, score, category_id].
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum overlap to suppress a lower-scored box.

    Returns:
        List of indices of the kept predictions, sorted by score descending.
    """
    return _batched_apply(predictions, nms, match_metric, match_threshold)


def greedy_nmm(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> dict[int, list[int]]:
    """Greedy non-maximum merging for axis-aligned bounding boxes.

    Instead of discarding overlapping boxes, merges them into the
    highest-scored box. Dispatches to the resolved backend.

    Args:
        predictions: Array of shape (N, 6) with columns
            [x1, y1, x2, y2, score, category_id].
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum overlap to merge a lower-scored box.

    Returns:
        Dict mapping each kept index to a list of indices merged into it.

    Raises:
        ValueError: If match_metric is not "IOU" or "IOS" (case insensitive).
    """
    match_metric = _validate_match_metric(match_metric)
    if len(predictions) == 0:
        return {}
    if len(predictions) == 1:
        return {0: []}
    return _dispatch("greedy_nmm", match_metric, len(predictions))(predictions, match_metric, match_threshold)


def batched_greedy_nmm(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> dict[int, list[int]]:
    """Apply greedy non-maximum merging independently per category.

    Args:
        predictions: Array of shape (N, 6) with columns
            [x1, y1, x2, y2, score, category_id].
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum overlap to merge a lower-scored box.

    Returns:
        Dict mapping each kept index to a list of indices merged into it.
    """
    if len(predictions) == 0:
        return {}
    return _batched_apply(predictions, greedy_nmm, match_metric, match_threshold)


def nmm(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> dict[int, list[int]]:
    """Non-maximum merging (non-greedy, transitive) for axis-aligned bounding boxes.

    Unlike greedy NMM, this variant allows transitive merging: if box A
    merges with B and B merges with C, all three are merged together.
    Dispatches to the resolved backend.

    Args:
        predictions: Array of shape (N, 6) with columns
            [x1, y1, x2, y2, score, category_id].
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum overlap to merge a lower-scored box.

    Returns:
        Dict mapping each kept index to a list of indices merged into it.

    Raises:
        ValueError: If match_metric is not "IOU" or "IOS" (case insensitive).
    """
    match_metric = _validate_match_metric(match_metric)
    if len(predictions) == 0:
        return {}
    if len(predictions) == 1:
        return {0: []}
    return _dispatch("nmm", match_metric, len(predictions))(predictions, match_metric, match_threshold)


def batched_nmm(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> dict[int, list[int]]:
    """Apply non-maximum merging (non-greedy, transitive) independently per category.

    Args:
        predictions: Array of shape (N, 6) with columns
            [x1, y1, x2, y2, score, category_id].
        match_metric: Overlap metric, "IOU" or "IOS".
        match_threshold: Minimum overlap to merge a lower-scored box.

    Returns:
        Dict mapping each kept index to a list of indices merged into it.
    """
    if len(predictions) == 0:
        return {}
    return _batched_apply(predictions, nmm, match_metric, match_threshold)


# ---------------------------------------------------------------------------
# Postprocess classes
# ---------------------------------------------------------------------------


class PostprocessPredictions(ABC):
    """Abstract base class for postprocessing object prediction lists.

    Subclasses implement a specific strategy (NMS, NMM, greedy NMM, etc.)
    to reduce overlapping detections produced by sliced inference.

    Args:
        match_threshold: Minimum overlap value (IoU or IoS) to consider
            two predictions as matching.
        match_metric: Overlap metric, "IOU" or "IOS".
        class_agnostic: If True, apply postprocessing across all
            categories. If False, apply per category independently.
    """

    def __init__(
        self,
        match_threshold: float = 0.5,
        match_metric: str = "IOU",
        class_agnostic: bool = True,
    ) -> None:
        """Initialize the postprocessor with configuration parameters.

        Args:
            match_threshold: Minimum overlap value (IoU or IoS) to consider
                two predictions as matching.
            match_metric: Overlap metric, "IOU" or "IOS".
            class_agnostic: If True, apply postprocessing across all
                categories. If False, apply per category independently.

        Raises:
            ValueError: If match_metric is not "IOU" or "IOS" (case insensitive).
        """
        match_metric = _validate_match_metric(match_metric)
        self.match_threshold = match_threshold
        self.class_agnostic = class_agnostic
        self.match_metric = match_metric

    @abstractmethod
    def __call__(self, object_predictions: list[ObjectPrediction]) -> list[ObjectPrediction]:
        """Apply postprocessing to the list of predictions.

        Args:
            object_predictions: List of ObjectPrediction instances to postprocess.

        Returns:
            List of postprocessed ObjectPrediction instances.
        """
        pass


def _apply_merge(
    object_prediction_list: ObjectPredictionList | list[ObjectPrediction],
    keep_to_merge_list: dict[int, list[int]],
) -> list[ObjectPrediction]:
    """Apply merge operations using the keep-to-merge mapping.

    Shared merge logic for NMM and GreedyNMM postprocess classes.
    For each kept prediction, merges every listed prediction (bounding
    boxes, masks, scores, and categories) into it. The backend already
    grouped the predictions, so no overlap is checked again: a check against
    the kept prediction, which grows with every merge, would drop a
    prediction that joined transitively (NMM) or that matched the kept
    prediction before an earlier merge grew it (greedy NMM).

    Args:
        object_prediction_list: The full list of object predictions.
        keep_to_merge_list: Dict mapping each kept index to a list of
            indices that should be merged into it.

    Returns:
        List of merged ObjectPrediction instances.
    """
    preds = (
        object_prediction_list.list
        if isinstance(object_prediction_list, ObjectPredictionList)
        else object_prediction_list
    )
    selected: list[ObjectPrediction] = []
    for keep_ind, merge_ind_list in keep_to_merge_list.items():
        keep_pred = preds[keep_ind]

        for merge_ind in merge_ind_list:
            keep_pred = merge_object_prediction_pair(keep_pred, preds[merge_ind])

        selected.append(keep_pred)
    return selected


class NMSPostprocess(PostprocessPredictions):
    """Postprocessor using Non-Maximum Suppression (NMS).

    Keeps the highest-scored prediction among overlapping boxes and
    discards the rest. Does not merge bounding boxes or masks.
    """

    def __call__(self, object_predictions: list[ObjectPrediction]) -> list[ObjectPrediction]:
        """Apply Non-Maximum Suppression to suppress overlapping predictions.

        Args:
            object_predictions: List of ObjectPrediction instances to suppress.

        Returns:
            List of suppressed ObjectPrediction instances.
        """
        if not object_predictions:
            return []
        preds_np = object_prediction_list_to_numpy(object_predictions)
        func = nms if self.class_agnostic else batched_nms
        keep = func(preds_np, match_threshold=self.match_threshold, match_metric=self.match_metric)
        return [object_predictions[i] for i in keep]


def _box_corners(box: Sequence[float]) -> list[float]:
    """Return the four corners of an upright box as a flat polygon."""
    x1, y1, x2, y2 = box
    return [x1, y1, x2, y1, x2, y2, x1, y2]


class RotatedNMSPostprocess(NMSPostprocess):
    """Postprocessor using Non-Maximum Suppression (NMS) for rotated boxes (OBB).

    Compares the rotated boxes, which are the four corners in the mask, instead of the upright boxes around them.
    Two ships side by side at an angle do not touch, but their upright boxes overlap a lot, so
    :class:`NMSPostprocess` would drop one of them. A prediction without a mask is compared by its upright box.
    Runs on numpy with every backend.
    """

    def __call__(self, object_predictions: list[ObjectPrediction]) -> list[ObjectPrediction]:
        """Apply Non-Maximum Suppression to suppress overlapping rotated predictions.

        Args:
            object_predictions: List of ObjectPrediction instances to suppress.

        Returns:
            List of suppressed ObjectPrediction instances, sorted by score descending.
        """
        if len(object_predictions) < 2 or matches_all_pairs(self.match_threshold):
            return super().__call__(object_predictions)
        preds_np = object_prediction_list_to_numpy(object_predictions)
        matches: list[list[int]] = [[] for _ in object_predictions]
        for i, j in self._matching_pairs(object_predictions, preds_np):
            matches[i].append(j)
            matches[j].append(i)

        keep: list[int] = []
        suppressed: set[int] = set()
        for i in _score_tiebreak_order(*preds_np[:, :5].T).tolist():
            if i not in suppressed:
                keep.append(i)
                suppressed.update(matches[i])
        return [object_predictions[i] for i in keep]

    def _matching_pairs(
        self, object_predictions: list[ObjectPrediction], preds_np: np.ndarray
    ) -> Iterator[tuple[int, int]]:
        """Yield the indices of every two predictions whose rotated boxes overlap enough."""
        shapes = [p.mask.segmentation if p.mask else [_box_corners(p.bbox.box)] for p in object_predictions]
        areas = polygon_areas(shapes)
        # rotated boxes can only overlap where the upright boxes around them do
        for left, right in _overlapping_pairs(preds_np[:, :4]):
            if not self.class_agnostic:
                same_class = preds_np[left, 5] == preds_np[right, 5]
                left, right = left[same_class], right[same_class]
            total = areas[left] + areas[right]
            # the even-odd area of two shapes together leaves out the part they share, in both of them
            shared = (total - polygon_areas([shapes[i] + shapes[j] for i, j in zip(left, right)])) / 2
            denominator = total - shared if self.match_metric == "IOU" else np.minimum(areas[left], areas[right])
            matched = _safe_ratio(shared, denominator).astype(np.float32) >= self.match_threshold
            yield from zip(left[matched].tolist(), right[matched].tolist())


class NMMPostprocess(PostprocessPredictions):
    """Postprocessor using Non-Maximum Merging (NMM) with transitive merging.

    Instead of discarding overlapping detections, merges their bounding
    boxes, masks, and scores. Uses non-greedy transitive merging: if A
    overlaps B and B overlaps C, all three are merged even if A does not
    directly overlap C.
    """

    _agnostic_func = staticmethod(nmm)
    _batched_func = staticmethod(batched_nmm)

    def __call__(self, object_predictions: list[ObjectPrediction]) -> list[ObjectPrediction]:
        """Apply Non-Maximum Merging to merge overlapping predictions.

        Args:
            object_predictions: List of ObjectPrediction instances to merge.

        Returns:
            List of merged ObjectPrediction instances.
        """
        if not object_predictions:
            return []
        preds_np = object_prediction_list_to_numpy(object_predictions)
        func = self._agnostic_func if self.class_agnostic else self._batched_func
        keep_to_merge = func(preds_np, match_threshold=self.match_threshold, match_metric=self.match_metric)
        return _apply_merge(object_predictions, keep_to_merge)


class GreedyNMMPostprocess(NMMPostprocess):
    """Postprocessor using Greedy Non-Maximum Merging (NMM).

    Similar to NMM but uses a greedy strategy: each kept prediction only
    merges boxes that directly overlap with it (no transitive merging).
    This is faster than full NMM and produces tighter merged boxes.
    """

    _agnostic_func = staticmethod(greedy_nmm)
    _batched_func = staticmethod(batched_greedy_nmm)


class StitchPostprocess(PostprocessPredictions):
    """Postprocessor that trusts whole boxes over boxes cut by a slice border.

    Whole boxes go through NMS with IOU. A cut box is dropped when a kept whole box of its class covers at least
    ``match_threshold`` of it. The other cut boxes are pieces of objects no slice saw whole. Pieces that continue in
    the next slice are joined first, then greedy NMM joins the rest. ``match_metric`` is not used.
    """

    def __call__(self, object_predictions: list[ObjectPrediction]) -> list[ObjectPrediction]:
        """Keep the whole boxes and join the pieces of the objects that only have cut boxes.

        Args:
            object_predictions: List of ObjectPrediction instances, with ``is_cut`` set on the cut ones.

        Returns:
            List of ObjectPrediction instances, the whole ones first.
        """
        kept = NMSPostprocess(self.match_threshold, "IOU", self.class_agnostic)(
            [p for p in object_predictions if not p.is_cut]
        )
        cut = [p for p in object_predictions if p.is_cut]
        if kept and cut:
            covered = self._covered(object_prediction_list_to_numpy(cut), object_prediction_list_to_numpy(kept))
            cut = [p for p, is_covered in zip(cut, covered) if not is_covered]
        joined = GreedyNMMPostprocess(self.match_threshold, "IOS", self.class_agnostic)(self._join_slices(cut))
        for prediction in joined:
            prediction.is_cut = True
        return kept + joined

    def _join_slices(self, cut: list[ObjectPrediction]) -> list[ObjectPrediction]:
        """Join the pieces that continue in the next slice, however little of them the two slices share."""
        if len(cut) < 2:
            return cut
        boxes = object_prediction_list_to_numpy(cut)
        sides = np.array([p.cut_sides for p in cut])
        group = np.arange(len(cut))
        for left, right in _overlapping_pairs(boxes[:, :4]):
            first, second = np.concatenate([left, right]), np.concatenate([right, left])
            a, b = boxes[first], boxes[second]
            linked = np.zeros(len(first), dtype=bool)
            for x, y in ((0, 1), (1, 0)):
                # the first piece is cut at its end, the second one at its start, and they line up on the other axis
                follows = sides[first, x + 2] & sides[second, x] & (a[:, x] < b[:, x]) & (a[:, x + 2] < b[:, x + 2])
                shared = np.minimum(a[:, y + 2], b[:, y + 2]) - np.maximum(a[:, y], b[:, y])
                total = np.maximum(a[:, y + 2], b[:, y + 2]) - np.minimum(a[:, y], b[:, y])
                linked |= follows & (shared >= self.match_threshold * total)
            if not self.class_agnostic:
                linked &= a[:, 5] == b[:, 5]
            for i, j in zip(first[linked], second[linked]):
                group[group == group[j]] = group[i]
        pieces: dict[int, list[int]] = {}
        for i in np.argsort(-boxes[:, 4], kind="stable").tolist():
            pieces.setdefault(int(group[i]), []).append(i)
        return _apply_merge(cut, {keep: rest for keep, *rest in pieces.values()})

    def _covered(self, cut: np.ndarray, whole: np.ndarray) -> np.ndarray:
        """Return for each cut box whether one of the whole boxes covers enough of it."""
        boxes = np.concatenate([cut, whole])
        areas = (cut[:, 2:4] - cut[:, :2]).prod(axis=1)
        covered = np.zeros(len(cut), dtype=bool)
        for left, right in _overlapping_pairs(boxes[:, :4]):
            left, right = np.minimum(left, right), np.maximum(left, right)
            pairs = (left < len(cut)) & (right >= len(cut))
            if not self.class_agnostic:
                pairs &= boxes[left, 5] == boxes[right, 5]
            left, right = left[pairs], right[pairs]
            sides = np.minimum(boxes[left, 2:4], boxes[right, 2:4]) - np.maximum(boxes[left, :2], boxes[right, :2])
            shared = sides.clip(0).prod(axis=1)
            covered[left[(shared > 0) & (shared >= self.match_threshold * areas[left])]] = True
        return covered


class LSNMSPostprocess(PostprocessPredictions):
    """Postprocessor using Locality-Sensitive NMS from the ``lsnms`` package.

    Uses a spatial index for fast neighbor lookup, making it efficient for
    large numbers of predictions. Only supports IoU metric (not IoS).
    Requires the ``lsnms`` package (``pip install lsnms>0.3.1``).

    Note:
        This postprocessor is experimental and not recommended for
        production use.
    """

    def __call__(self, object_predictions: list[ObjectPrediction]) -> list[ObjectPrediction]:
        """Apply Locality-Sensitive NMS to suppress overlapping predictions.

        Args:
            object_predictions: List of ObjectPrediction instances to suppress.

        Returns:
            List of suppressed ObjectPrediction instances.

        Raises:
            ModuleNotFoundError: If the lsnms package is not installed.
            NotImplementedError: If match_metric is not "IOU".
        """
        try:
            from lsnms import nms
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                'Please run "pip install lsnms>0.3.1" to install lsnms first for lsnms utilities.'
            )

        if self.match_metric == "IOS":
            raise NotImplementedError(f"match_metric={self.match_metric} is not supported for LSNMSPostprocess")

        logger.warning("LSNMSPostprocess is experimental and not recommended to use.")

        if not object_predictions:
            return []

        object_prediction_list = ObjectPredictionList(object_predictions)
        preds_np = object_prediction_list.tonumpy()

        boxes = preds_np[:, :4]
        scores = preds_np[:, 4]
        class_ids = preds_np[:, 5].astype("int64")

        keep = nms(
            boxes, scores, iou_threshold=self.match_threshold, class_ids=None if self.class_agnostic else class_ids
        )

        selected = object_prediction_list[keep].tolist()
        if not isinstance(selected, list):
            selected = [selected]
        return selected
