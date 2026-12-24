"""Torchvision GPU-accelerated postprocessing backend.

Uses torchvision.ops.nms for GPU NMS (IOU only).
For IOS and NMM, computes the IoU/IoS matrix on GPU via torch
and runs the merge logic on CPU via shared functions.
"""

from functools import lru_cache

import numpy as np
import torch
import torchvision

from sahi.postprocess._numpy_backend import (
    _prepare_matrix,
    _score_tiebreak_order,
    greedy_nmm_from_matrix,
    greedy_nmm_match_all,
    greedy_nmm_numpy,
    matches_all_pairs,
    nmm_from_matrix,
    nmm_match_all,
    nmm_numpy,
    nms_from_matrix,
    nms_match_all,
    nms_numpy,
)
from sahi.postprocess._sparse_backend import should_use_sparse
from sahi.postprocess.backends import GPU_MATRIX_MIN_BOXES, get_postprocess_device
from sahi.utils.torch_utils import select_device


@lru_cache(maxsize=1)
def _best_device() -> str:
    return str(select_device())


def _get_device() -> str:
    """Get the device of the model, or the best available torch device."""
    return get_postprocess_device() or _best_device()


def _compute_metric_matrix_torch(predictions: np.ndarray, match_metric: str) -> np.ndarray:
    """Compute pairwise IoU/IoS matrix using torch on GPU, return as numpy."""
    device = _get_device()
    boxes = torch.tensor(predictions[:, :4], dtype=torch.float32, device=device)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    inter_x1 = torch.maximum(x1[:, None], x1[None, :])
    inter_y1 = torch.maximum(y1[:, None], y1[None, :])
    inter_x2 = torch.minimum(x2[:, None], x2[None, :])
    inter_y2 = torch.minimum(y2[:, None], y2[None, :])
    inter = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

    if match_metric == "IOU":
        union = areas[:, None] + areas[None, :] - inter
        matrix = torch.where(union > 0, inter / union, 0.0)
    else:  # IOS
        smaller = torch.minimum(areas[:, None], areas[None, :])
        matrix = torch.where(smaller > 0, inter / smaller, 0.0)

    return matrix.cpu().numpy()


def _prepare_matrix_torch(predictions: np.ndarray, match_metric: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute metric matrix on CPU below crossover and GPU above, plus tiebreak order."""
    if len(predictions) < GPU_MATRIX_MIN_BOXES:
        return _prepare_matrix(predictions, match_metric)
    matrix = _compute_metric_matrix_torch(predictions, match_metric)
    boxes = predictions[:, :4]
    scores = predictions[:, 4]
    sorted_idxs = _score_tiebreak_order(boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], scores)
    return matrix, sorted_idxs


# ---------------------------------------------------------------------------
# Public torchvision backend functions
# ---------------------------------------------------------------------------


def nms_torchvision(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> list[int]:
    """NMS using torchvision.ops.nms (GPU-accelerated for IOU)."""
    if len(predictions) == 0:
        return []

    if matches_all_pairs(match_threshold):
        return nms_match_all(predictions)

    if match_metric == "IOU":
        device = "cpu" if len(predictions) < GPU_MATRIX_MIN_BOXES else _get_device()
        # Visit the boxes in the same order as the other backends: torchvision
        # would break score ties its own way, and float32 scores can tie when
        # float64 ones do not, so hand it strictly decreasing ranks instead.
        order = _score_tiebreak_order(
            predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3], predictions[:, 4]
        )
        boxes = torch.tensor(predictions[order, :4], dtype=torch.float32, device=device)
        ranks = torch.arange(len(order), 0, -1, dtype=torch.float32, device=device)
        # torchvision suppresses a box whose IoU is above the threshold, the other
        # backends one whose IoU reaches it. IoU is a float32 here, so pass the
        # largest float32 below the threshold.
        threshold = np.float32(match_threshold)
        while threshold >= match_threshold:
            threshold = np.nextafter(threshold, np.float32(-np.inf))
        keep = torchvision.ops.nms(boxes, ranks, float(threshold))
        return order[keep.cpu().numpy()].tolist()

    # IOS: compute matrix on GPU, greedy loop on CPU
    if should_use_sparse(len(predictions), match_threshold):
        return nms_numpy(predictions, match_metric, match_threshold)
    matrix, sorted_idxs = _prepare_matrix_torch(predictions, match_metric)
    return nms_from_matrix(matrix, sorted_idxs, match_threshold)


def greedy_nmm_torchvision(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> dict[int, list[int]]:
    """Greedy NMM: compute metric matrix on GPU, merge logic on CPU."""
    if matches_all_pairs(match_threshold):
        return greedy_nmm_match_all(predictions)
    if should_use_sparse(len(predictions), match_threshold):
        return greedy_nmm_numpy(predictions, match_metric, match_threshold)
    matrix, sorted_idxs = _prepare_matrix_torch(predictions, match_metric)
    return greedy_nmm_from_matrix(matrix, sorted_idxs, match_threshold)


def nmm_torchvision(
    predictions: np.ndarray,
    match_metric: str = "IOU",
    match_threshold: float = 0.5,
) -> dict[int, list[int]]:
    """NMM: compute metric matrix on GPU, transitive merge logic on CPU."""
    if matches_all_pairs(match_threshold):
        return nmm_match_all(predictions)
    if should_use_sparse(len(predictions), match_threshold):
        return nmm_numpy(predictions, match_metric, match_threshold)
    matrix, sorted_idxs = _prepare_matrix_torch(predictions, match_metric)
    return nmm_from_matrix(matrix, sorted_idxs, predictions[:, 4], predictions[:, :4], match_threshold)
