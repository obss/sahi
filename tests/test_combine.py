"""Tests for NMS/NMM postprocessing and backend registry."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sahi.postprocess.backends import GPU_MATRIX_MIN_BOXES
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    NMMPostprocess,
    NMSPostprocess,
    batched_greedy_nmm,
    batched_nmm,
    batched_nms,
    greedy_nmm,
    nmm,
    nms,
)


def make_pred(x1: float, y1: float, x2: float, y2: float, score: float, cid: int) -> list:
    """Create a prediction list with bounding box and score."""
    return [x1, y1, x2, y2, score, cid]


PREDS_NMS = [
    make_pred(0, 0, 10, 10, 0.9, 1),
    make_pred(1, 1, 9, 9, 0.8, 1),
    make_pred(100, 100, 110, 110, 0.7, 1),
]

PREDS_BATCHED_NMS = [
    make_pred(0, 0, 10, 10, 0.9, 1),
    make_pred(1, 1, 9, 9, 0.8, 2),
    make_pred(0, 0, 10, 10, 0.85, 1),
]

PREDS_NMM = [
    make_pred(0, 0, 20, 20, 0.95, 1),
    make_pred(2, 2, 10, 10, 0.5, 1),
    make_pred(5, 5, 15, 15, 0.4, 1),
]

PREDS_BATCHED_NMM = [
    make_pred(0, 0, 20, 20, 0.95, 1),
    make_pred(2, 2, 10, 10, 0.5, 2),
    make_pred(3, 3, 11, 11, 0.4, 2),
]


# ===========================================================================
# Edge cases
# ===========================================================================


class TestEdgeCases:
    """Test edge cases for NMS/NMM functions."""

    @pytest.mark.parametrize("postprocess", [batched_greedy_nmm, batched_nmm])
    def test_batched_merging_empty(self, postprocess: Callable[..., dict[int, list[int]]]) -> None:
        """Empty batched merging results retain the mapping interface."""
        result = postprocess(np.empty((0, 6), dtype=np.float32))
        assert result == {}

    def test_batched_nms_empty(self) -> None:
        """Empty batched suppression returns a list of kept indices."""
        assert batched_nms(np.empty((0, 6), dtype=np.float32)) == []

    @pytest.mark.parametrize("postprocess", [nms, greedy_nmm, nmm, batched_nms, batched_greedy_nmm, batched_nmm])
    @pytest.mark.parametrize("match_metric", ["iou", "IoU", "IOU ", ""])
    def test_unknown_match_metric_raises(self, postprocess: Callable[..., Any], match_metric: str) -> None:
        """A misspelled metric must not silently fall back to IOS."""
        preds = np.array(PREDS_NMS, dtype=np.float32)
        with pytest.raises(ValueError, match="Unknown match_metric"):
            postprocess(preds, match_metric=match_metric)

    @pytest.mark.parametrize("postprocess_class", [NMSPostprocess, NMMPostprocess, GreedyNMMPostprocess])
    def test_postprocess_class_unknown_match_metric_raises(self, postprocess_class: type[NMSPostprocess]) -> None:
        """Postprocess classes reject an unknown metric at construction."""
        with pytest.raises(ValueError, match="Unknown match_metric"):
            postprocess_class(match_metric="iou")

    def test_iou_and_ios_differ_on_nested_boxes(self) -> None:
        """Nested boxes: IoU keeps both, IoS suppresses the inner box."""
        preds = np.array(
            [
                make_pred(0, 0, 100, 100, 0.9, 1),
                make_pred(0, 0, 10, 10, 0.8, 1),
            ],
            dtype=np.float32,
        )
        assert nms(preds, match_metric="IOU", match_threshold=0.5) == [0, 1]
        assert nms(preds, match_metric="IOS", match_threshold=0.5) == [0]

    @pytest.mark.parametrize("postprocess_class", [GreedyNMMPostprocess, NMMPostprocess])
    def test_class_aware_merging_empty(self, postprocess_class: type[NMMPostprocess]) -> None:
        """Class-aware postprocessors accept images without detections."""
        assert postprocess_class(class_agnostic=False)([]) == []

    def test_nms_empty(self) -> None:
        """Test NMS with empty predictions."""
        preds = np.array([], dtype=np.float32).reshape(0, 6)
        assert nms(preds) == []

    def test_nms_single(self) -> None:
        """Test NMS with single prediction."""
        preds = np.array([make_pred(0, 0, 10, 10, 0.9, 1)], dtype=np.float32)
        assert nms(preds) == [0]

    def test_greedy_nmm_empty(self) -> None:
        """Test greedy NMM with empty predictions."""
        preds = np.array([], dtype=np.float32).reshape(0, 6)
        assert greedy_nmm(preds) == {}

    def test_greedy_nmm_single(self) -> None:
        """Test greedy NMM with single prediction."""
        preds = np.array([make_pred(0, 0, 10, 10, 0.9, 1)], dtype=np.float32)
        result = greedy_nmm(preds)
        assert result == {0: []}

    def test_nmm_single(self) -> None:
        """Test NMM with single prediction."""
        preds = np.array([make_pred(0, 0, 10, 10, 0.9, 1)], dtype=np.float32)
        result = nmm(preds)
        assert result == {0: []}

    def test_nms_identical_boxes(self) -> None:
        """Test NMS with identical bounding boxes."""
        preds = np.array(
            [
                make_pred(0, 0, 10, 10, 0.9, 1),
                make_pred(0, 0, 10, 10, 0.8, 1),
            ],
            dtype=np.float32,
        )
        keep = nms(preds, match_threshold=0.5)
        assert len(keep) == 1
        assert 0 in keep

    def test_nms_non_overlapping(self) -> None:
        """Test NMS with non-overlapping boxes."""
        preds = np.array(
            [
                make_pred(0, 0, 10, 10, 0.9, 1),
                make_pred(50, 50, 60, 60, 0.8, 1),
                make_pred(100, 100, 110, 110, 0.7, 1),
            ],
            dtype=np.float32,
        )
        keep = nms(preds, match_threshold=0.5)
        assert len(keep) == 3  # all kept -- no overlap

    def test_nms_equal_scores_deterministic(self) -> None:
        """Test NMS determinism with equal scores."""
        preds = np.array(
            [
                make_pred(0, 0, 10, 10, 0.9, 1),
                make_pred(1, 1, 11, 11, 0.9, 1),
            ],
            dtype=np.float32,
        )
        keep1 = nms(preds, match_threshold=0.5)
        keep2 = nms(preds, match_threshold=0.5)
        assert keep1 == keep2  # deterministic tie-breaking


# ===========================================================================
# IOS metric tests
# ===========================================================================


class TestIOSMetric:
    """Test IOS metric functionality."""

    def test_nms_ios_small_inside_large(self) -> None:
        """Small box fully inside large box: IOS=1.0 (suppressed), IOU < 1.0."""
        preds = np.array(
            [
                make_pred(0, 0, 100, 100, 0.9, 1),  # large box
                make_pred(10, 10, 20, 20, 0.8, 1),  # small box fully inside
            ],
            dtype=np.float32,
        )
        keep_ios = nms(preds, match_metric="IOS", match_threshold=0.5)
        assert len(keep_ios) == 1  # small box suppressed (IOS = 1.0)

    def test_nms_iou_vs_ios_differ(self) -> None:
        """Test difference between IOU and IOS metrics."""
        """IOU and IOS give different results for asymmetric overlap."""
        preds = np.array(
            [
                make_pred(0, 0, 100, 100, 0.9, 1),
                make_pred(10, 10, 20, 20, 0.8, 1),
            ],
            dtype=np.float32,
        )
        keep_iou = nms(preds, match_metric="IOU", match_threshold=0.5)
        keep_ios = nms(preds, match_metric="IOS", match_threshold=0.5)
        # IOU of small inside large is ~1% (100/10000+100-100), below threshold
        # IOS is 100% (small fully inside large)
        assert len(keep_iou) == 2  # both kept with IOU
        assert len(keep_ios) == 1  # small suppressed with IOS

    def test_greedy_nmm_ios(self) -> None:
        """Test greedy NMM with IOS metric."""
        preds = np.array(
            [
                make_pred(0, 0, 100, 100, 0.9, 1),
                make_pred(10, 10, 20, 20, 0.8, 1),
            ],
            dtype=np.float32,
        )
        result = greedy_nmm(preds, match_metric="IOS", match_threshold=0.5)
        assert 0 in result
        assert 1 in result[0]

    def test_nmm_ios(self) -> None:
        """Test NMM with IOS metric."""
        preds = np.array(
            [
                make_pred(0, 0, 100, 100, 0.9, 1),
                make_pred(10, 10, 20, 20, 0.8, 1),
            ],
            dtype=np.float32,
        )
        result = nmm(preds, match_metric="IOS", match_threshold=0.5)
        assert 0 in result
        assert 1 in result[0]

    def test_batched_nms_ios(self) -> None:
        """Test batched NMS with IOS metric."""
        preds = np.array(
            [
                make_pred(0, 0, 100, 100, 0.9, 1),
                make_pred(10, 10, 20, 20, 0.8, 1),
                make_pred(0, 0, 100, 100, 0.7, 2),
                make_pred(10, 10, 20, 20, 0.6, 2),
            ],
            dtype=np.float32,
        )
        keep = batched_nms(preds, match_metric="IOS", match_threshold=0.5)
        assert len(keep) == 2  # one per category


# ===========================================================================
# Core NMS/NMM tests
# ===========================================================================


class TestNMS:
    """Test NMS core functionality."""

    def test_basic(self) -> None:
        """Test basic NMS operation."""
        preds = np.array(PREDS_NMS, dtype=np.float32)
        keep = nms(preds, match_metric="IOU", match_threshold=0.5)
        assert 0 in keep and 2 in keep
        assert 1 not in keep

    def test_batched_class_aware(self) -> None:
        """Test batched NMS with class-aware filtering."""
        preds = np.array(PREDS_BATCHED_NMS, dtype=np.float32)
        keep = batched_nms(preds, match_metric="IOU", match_threshold=0.5)
        assert 0 in keep and 1 in keep
        assert 2 not in keep

    def test_high_threshold_keeps_all(self) -> None:
        """Test NMS with high threshold."""
        preds = np.array(PREDS_NMS, dtype=np.float32)
        keep = nms(preds, match_metric="IOU", match_threshold=0.99)
        assert len(keep) == 3  # threshold too high, nothing suppressed


class TestNMM:
    """Test NMM core functionality."""

    def test_merge_mapping(self) -> None:
        """Test NMM merge mapping."""
        preds = np.array(PREDS_NMM, dtype=np.float32)
        result = nmm(preds, match_metric="IOU", match_threshold=0.1)
        assert 0 in result
        assert 1 in result[0] and 2 in result[0]

    def test_batched_class_aware(self) -> None:
        """Test class-aware batched NMM."""
        preds = np.array(PREDS_BATCHED_NMM, dtype=np.float32)
        result = batched_nmm(preds, match_metric="IOU", match_threshold=0.1)
        merged_any = any(2 in v for v in result.values())
        assert merged_any


class TestTorchvisionNMS:
    """The torchvision backend keeps the same boxes as the numpy backend."""

    @pytest.mark.parametrize(
        ("preds", "expected"),
        [
            # IoU = 100 / 200, exactly the threshold
            ([make_pred(0, 0, 10, 10, 0.9, 1), make_pred(0, 0, 10, 20, 0.8, 1)], [0]),
            # equal scores: the box that sorts first by coordinates is kept
            ([make_pred(1, 0, 11, 10, 0.9, 1), make_pred(0, 0, 10, 10, 0.9, 1)], [1]),
            # scores that are only equal once cast to float32
            ([make_pred(1, 0, 11, 10, 0.9, 1), make_pred(0, 0, 10, 10, 0.9 + 1e-9, 1)], [1]),
        ],
    )
    def test_iou_nms_edge_cases(self, preds: list, expected: list[int]) -> None:
        """Ties and overlaps equal to the threshold are settled as on the other backends."""
        pytest.importorskip("torchvision")
        from sahi.postprocess._numpy_backend import nms_numpy
        from sahi.postprocess._torchvision_backend import nms_torchvision

        predictions = np.array(preds, dtype=np.float64)
        assert nms_numpy(predictions, "IOU", 0.5) == expected
        assert nms_torchvision(predictions, "IOU", 0.5) == expected


class TestGreedyNMM:
    """Test greedy NMM functionality."""

    def test_basic(self) -> None:
        """Test basic greedy NMM operation."""
        preds = np.array(PREDS_NMM, dtype=np.float32)
        result = greedy_nmm(preds, match_metric="IOU", match_threshold=0.1)
        assert 0 in result
        assert set(result[0]) == {1, 2}

    def test_batched(self) -> None:
        """Test batched greedy NMM operation."""
        preds = np.array(PREDS_NMM, dtype=np.float32)
        result = batched_greedy_nmm(preds, match_metric="IOU", match_threshold=0.1)
        assert any(len(v) > 0 for v in result.values())


# ===========================================================================
# PostprocessPredictions classes
# ===========================================================================


def _make_object_predictions(preds_data: list) -> list:
    """Create ObjectPrediction objects for testing postprocess classes.

    Args:
        preds_data: List of prediction data.

    Returns:
        List of ObjectPrediction objects.
    """
    from sahi.prediction import ObjectPrediction

    predictions = []
    for p in preds_data:
        predictions.append(
            ObjectPrediction(
                bbox=p[:4],
                score=p[4],
                category_id=int(p[5]),
                category_name=str(int(p[5])),
            )
        )
    return predictions


class TestPostprocessClasses:
    """Test postprocess classes."""

    def test_nms_postprocess(self) -> None:
        """Test NMSPostprocess class."""
        obj_preds = _make_object_predictions(PREDS_NMS)
        pp = NMSPostprocess(match_threshold=0.5, match_metric="IOU")
        result = pp(obj_preds)
        assert len(result) == 2  # 3 input → 2 after suppression

    def test_nms_postprocess_class_agnostic_false(self) -> None:
        """Test NMSPostprocess with class-aware mode."""
        obj_preds = _make_object_predictions(PREDS_BATCHED_NMS)
        pp = NMSPostprocess(match_threshold=0.5, match_metric="IOU", class_agnostic=False)
        result = pp(obj_preds)
        assert len(result) == 2  # class 1: keep 1, class 2: keep 1

    def test_nmm_postprocess(self) -> None:
        """Test NMMPostprocess class."""
        obj_preds = _make_object_predictions(PREDS_NMM)
        pp = NMMPostprocess(match_threshold=0.1, match_metric="IOU")
        result = pp(obj_preds)
        assert len(result) >= 1  # at least the keeper survives

    def test_greedy_nmm_postprocess(self) -> None:
        """Test GreedyNMMPostprocess class."""
        obj_preds = _make_object_predictions(PREDS_NMM)
        pp = GreedyNMMPostprocess(match_threshold=0.1, match_metric="IOU")
        result = pp(obj_preds)
        assert len(result) >= 1

    @pytest.mark.parametrize("postprocess_cls", [NMMPostprocess, GreedyNMMPostprocess])
    @pytest.mark.parametrize(
        ("match_metric", "second_box", "merged_box"),
        [
            ("IOS", [5, 0, 15, 10], [0, 0, 15, 10]),  # IoS = 50 / 100
            ("IOU", [0, 0, 10, 20], [0, 0, 10, 20]),  # IoU = 100 / 200
        ],
    )
    def test_merge_postprocess_at_exact_threshold(
        self, postprocess_cls: type, match_metric: str, second_box: list, merged_box: list
    ) -> None:
        """A box whose overlap equals the threshold is merged, not dropped."""
        obj_preds = _make_object_predictions([make_pred(0, 0, 10, 10, 0.9, 1), make_pred(*second_box, 0.8, 1)])
        pp = postprocess_cls(match_threshold=0.5, match_metric=match_metric)
        result = pp(obj_preds)
        assert len(result) == 1
        assert result[0].bbox.to_xyxy() == merged_box

    @pytest.mark.parametrize("class_agnostic", [True, False])
    def test_nmm_postprocess_keeps_transitive_merge(self, class_agnostic: bool) -> None:
        """A box that only matches another merged box is merged into the keeper, not dropped."""
        # IoU(A, B) = IoU(B, C) = 1/3 and IoU(A, C) = 0, so C joins A only through B
        obj_preds = _make_object_predictions(
            [make_pred(0, 0, 10, 10, 0.9, 1), make_pred(5, 0, 15, 10, 0.8, 1), make_pred(10, 0, 20, 10, 0.7, 1)]
        )
        pp = NMMPostprocess(match_threshold=0.3, match_metric="IOU", class_agnostic=class_agnostic)
        result = pp(obj_preds)
        assert len(result) == 1
        assert result[0].bbox.to_xyxy() == [0, 0, 20, 10]

    def test_greedy_nmm_postprocess_merges_every_match_of_keeper(self) -> None:
        """Both boxes match the first one, so both are merged even after the first merge has grown it."""
        obj_preds = _make_object_predictions(
            [make_pred(0, 0, 10, 10, 0.9, 1), make_pred(0, 0, 10, 100, 0.8, 1), make_pred(0, 0, 100, 10, 0.7, 1)]
        )
        result = GreedyNMMPostprocess(match_threshold=0.5, match_metric="IOS")(obj_preds)
        assert [pred.bbox.to_xyxy() for pred in result] == [[0, 0, 100, 100]]

    def test_nms_postprocess_single(self) -> None:
        """Test NMSPostprocess with single prediction."""
        obj_preds = _make_object_predictions([make_pred(0, 0, 10, 10, 0.9, 1)])
        pp = NMSPostprocess(match_threshold=0.5)
        result = pp(obj_preds)
        assert len(result) == 1


# ===========================================================================
# Backend registry tests
# ===========================================================================


class TestBackendRegistry:
    """Test postprocess backend registry."""

    def test_set_and_get(self) -> None:
        """Test setting and getting postprocess backend."""
        from sahi.postprocess.backends import get_postprocess_backend, set_postprocess_backend

        original = get_postprocess_backend()
        try:
            for name in ("numpy", "numba", "torchvision", "auto"):
                set_postprocess_backend(name)
                assert get_postprocess_backend() == name
        finally:
            set_postprocess_backend(original)

    def test_invalid_backend_raises(self) -> None:
        """Test that invalid backend raises error."""
        from sahi.postprocess.backends import set_postprocess_backend

        with pytest.raises(ValueError, match="Unknown backend"):
            set_postprocess_backend("invalid_backend")

    def test_resolve_cache_invalidation(self) -> None:
        """Test cache invalidation on backend change."""
        from sahi.postprocess.backends import resolve_backend, set_postprocess_backend

        original = get_postprocess_backend()
        try:
            set_postprocess_backend("numpy")
            assert resolve_backend() == "numpy"
            set_postprocess_backend("auto")
            # After reset, cache should be cleared and re-resolved
            result = resolve_backend()
            assert result in ("numpy", "numba", "torchvision")
        finally:
            set_postprocess_backend(original)

    @pytest.mark.parametrize(
        ("cuda", "mps", "expected"),
        [(True, False, "torchvision"), (False, True, "torchvision"), (False, False, None)],
    )
    def test_auto_resolves_gpu_to_torchvision(
        self, monkeypatch: pytest.MonkeyPatch, cuda: bool, mps: bool, expected: str | None
    ) -> None:
        """Auto-detection picks torchvision on CUDA and on Apple MPS, but not on CPU."""
        import torch

        from sahi.postprocess.backends import resolve_backend, set_postprocess_backend

        pytest.importorskip("torchvision")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)

        original = get_postprocess_backend()
        try:
            set_postprocess_backend("auto")
            resolved = resolve_backend()
            if expected is None:
                assert resolved != "torchvision"
            else:
                assert resolved == expected
        finally:
            set_postprocess_backend(original)

    @pytest.mark.parametrize(
        ("func_type", "match_metric", "expected"),
        [
            ("nms", "IOU", "torchvision"),
            ("nms", "IOS", "numba"),
            ("greedy_nmm", "IOU", "numba"),
            ("greedy_nmm", "IOS", "numba"),
            ("nmm", "IOU", "torchvision"),
            ("nmm", "IOS", "torchvision"),
        ],
    )
    def test_auto_on_gpu_runs_small_greedy_nmm_and_ios_nms_on_numba(
        self, monkeypatch: pytest.MonkeyPatch, func_type: str, match_metric: str, expected: str
    ) -> None:
        """With "auto" on a GPU, small greedy NMM and IOS NMS inputs run on numba; the rest stay on torchvision."""
        import torch

        from sahi.postprocess import backends

        pytest.importorskip("torchvision")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr(backends, "is_available", lambda name: name in ("torchvision", "numba"))

        original = get_postprocess_backend()
        try:
            backends.set_postprocess_backend("auto")
            assert backends.resolve_backend() == "torchvision"
            assert backends.resolve_operation_backend(func_type, match_metric, GPU_MATRIX_MIN_BOXES - 1) == expected
            # From the GPU matrix cutoff on, every operation stays on torchvision.
            assert backends.resolve_operation_backend(func_type, match_metric, GPU_MATRIX_MIN_BOXES) == "torchvision"
        finally:
            backends.set_postprocess_backend(original)

    def test_auto_on_gpu_without_numba_stays_on_torchvision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without numba, "auto" on a GPU keeps every operation on torchvision."""
        import torch

        from sahi.postprocess import backends

        pytest.importorskip("torchvision")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(backends, "is_available", lambda name: name == "torchvision")

        original = get_postprocess_backend()
        try:
            backends.set_postprocess_backend("auto")
            for func_type in ("nms", "greedy_nmm", "nmm"):
                for match_metric in ("IOU", "IOS"):
                    assert backends.resolve_operation_backend(func_type, match_metric, 100) == "torchvision"
        finally:
            backends.set_postprocess_backend(original)

    def test_auto_on_gpu_dispatches_greedy_nmm_to_numba(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The dispatcher calls the numba function for greedy NMM with "auto" on a GPU."""
        import torch

        from sahi.postprocess import backends
        from sahi.postprocess.combine import _dispatch

        pytest.importorskip("torchvision")
        pytest.importorskip("numba")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

        original = get_postprocess_backend()
        try:
            backends.set_postprocess_backend("auto")
            assert _dispatch("greedy_nmm", "IOS", 100).__module__ == "sahi.postprocess._numba_backend"
            large = _dispatch("greedy_nmm", "IOS", GPU_MATRIX_MIN_BOXES)
            assert large.__module__ == "sahi.postprocess._torchvision_backend"
            assert _dispatch("nms", "IOU", 100).__module__ == "sahi.postprocess._torchvision_backend"
        finally:
            backends.set_postprocess_backend(original)

    def test_auto_on_gpu_falls_back_when_numba_fails_to_import(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """If numba is installed but fails to import, "auto" on a GPU runs greedy NMM on torchvision."""
        import importlib

        import torch

        from sahi.postprocess import backends, combine

        pytest.importorskip("torchvision")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(backends, "is_available", lambda name: name in ("torchvision", "numba"))
        real_import_module = importlib.import_module

        def import_module(name: str) -> Any:
            if name == "sahi.postprocess._numba_backend":
                raise ImportError("broken numba")
            return real_import_module(name)

        monkeypatch.setattr(combine.importlib, "import_module", import_module)

        original = get_postprocess_backend()
        try:
            backends.set_postprocess_backend("auto")
            func = combine._dispatch("greedy_nmm", "IOS", 100)
            assert func.__module__ == "sahi.postprocess._torchvision_backend"
            assert backends.resolve_operation_backend("greedy_nmm", "IOS", 100) == "torchvision"
        finally:
            backends.set_postprocess_backend(original)

    @pytest.mark.parametrize("name", ["numpy", "numba", "torchvision"])
    def test_pinned_backend_runs_every_operation(self, name: str) -> None:
        """A backend set explicitly runs every operation, whatever the metric."""
        from sahi.postprocess import backends

        original = get_postprocess_backend()
        try:
            backends.set_postprocess_backend(name)
            for func_type in ("nms", "greedy_nmm", "nmm"):
                for match_metric in ("IOU", "IOS"):
                    for num_predictions in (100, GPU_MATRIX_MIN_BOXES):
                        assert backends.resolve_operation_backend(func_type, match_metric, num_predictions) == name
        finally:
            backends.set_postprocess_backend(original)

    def test_forced_numpy_backend_dispatch(self) -> None:
        """Test NMS dispatch with forced numpy backend."""
        from sahi.postprocess.backends import set_postprocess_backend

        original = get_postprocess_backend()
        try:
            set_postprocess_backend("numpy")
            preds = np.array(PREDS_NMS, dtype=np.float32)
            keep = nms(preds, match_metric="IOU", match_threshold=0.5)
            assert 0 in keep and 2 in keep
        finally:
            set_postprocess_backend(original)


def get_postprocess_backend() -> str:
    """Get current postprocess backend.

    Returns:
        Name of the postprocess backend.
    """
    from sahi.postprocess.backends import get_postprocess_backend

    return get_postprocess_backend()


# ===========================================================================
# Numpy backend direct tests
# ===========================================================================


class TestNumpyBackend:
    """Test numpy backend directly."""

    def test_nms(self) -> None:
        """Test numpy backend NMS."""
        from sahi.postprocess._numpy_backend import nms_numpy

        preds = np.array(PREDS_NMS, dtype=np.float32)
        keep = nms_numpy(preds, match_metric="IOU", match_threshold=0.5)
        assert 0 in keep and 2 in keep
        assert 1 not in keep

    def test_greedy_nmm(self) -> None:
        """Test numpy backend greedy NMM."""
        from sahi.postprocess._numpy_backend import greedy_nmm_numpy

        preds = np.array(PREDS_NMM, dtype=np.float32)
        result = greedy_nmm_numpy(preds, match_metric="IOU", match_threshold=0.1)
        assert 0 in result
        assert set(result[0]) == {1, 2}

    def test_nmm(self) -> None:
        """Test numpy backend NMM."""
        from sahi.postprocess._numpy_backend import nmm_numpy

        preds = np.array(PREDS_NMM, dtype=np.float32)
        result = nmm_numpy(preds, match_metric="IOU", match_threshold=0.1)
        assert 0 in result
        assert 1 in result[0] and 2 in result[0]

    def test_metric_matrix_iou(self) -> None:
        """Test IOU metric matrix computation."""
        from sahi.postprocess._numpy_backend import compute_metric_matrix

        boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32)
        areas = np.array([100, 100], dtype=np.float32)
        matrix = compute_metric_matrix(boxes, areas, "IOU")
        assert matrix.shape == (2, 2)
        assert matrix[0, 1] == pytest.approx(1.0, abs=1e-5)  # identical boxes
        assert matrix[0, 0] == pytest.approx(1.0, abs=1e-5)  # self

    def test_metric_matrix_ios(self) -> None:
        """Test IOS metric matrix computation."""
        from sahi.postprocess._numpy_backend import compute_metric_matrix

        boxes = np.array([[0, 0, 100, 100], [10, 10, 20, 20]], dtype=np.float32)
        areas = np.array([10000, 100], dtype=np.float32)
        matrix = compute_metric_matrix(boxes, areas, "IOS")
        # Small box fully inside large: IOS = 100/100 = 1.0
        assert matrix[0, 1] == pytest.approx(1.0, abs=1e-5)

    def test_metric_matrix_no_overlap(self) -> None:
        """Test metric matrix with non-overlapping boxes."""
        from sahi.postprocess._numpy_backend import compute_metric_matrix

        boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
        areas = np.array([100, 100], dtype=np.float32)
        matrix = compute_metric_matrix(boxes, areas, "IOU")
        assert matrix[0, 1] == pytest.approx(0.0, abs=1e-5)


# ===========================================================================
# Numba backend parity tests
# ===========================================================================


class TestNumbaBackend:
    """Test numba backend parity with numpy."""

    @pytest.fixture(autouse=True)
    def _skip_no_numba(self) -> None:
        """Skip tests if numba is not installed."""
        pytest.importorskip("numba")

    def test_nms_parity(self) -> None:
        """Test numba and numpy NMS parity."""
        from sahi.postprocess._numba_backend import nms_numba
        from sahi.postprocess._numpy_backend import nms_numpy

        preds = np.array(PREDS_NMS, dtype=np.float32)
        assert nms_numpy(preds, "IOU", 0.5) == nms_numba(preds, "IOU", 0.5)

    def test_greedy_nmm_parity(self) -> None:
        """Test numba and numpy greedy NMM parity."""
        from sahi.postprocess._numba_backend import greedy_nmm_numba
        from sahi.postprocess._numpy_backend import greedy_nmm_numpy

        preds = np.array(PREDS_NMM, dtype=np.float32)
        assert greedy_nmm_numpy(preds, "IOU", 0.1) == greedy_nmm_numba(preds, "IOU", 0.1)

    def test_greedy_nmm_merge_order_parity(self) -> None:
        """Test numba preserves numpy greedy NMM merge ordering."""
        from sahi.postprocess._numba_backend import greedy_nmm_numba
        from sahi.postprocess._numpy_backend import greedy_nmm_numpy

        preds = np.array(
            [
                make_pred(0, 0, 10, 10, 0.7, 1),
                make_pred(0, 0, 10, 10, 0.8, 1),
                make_pred(0, 0, 10, 10, 0.9, 1),
            ],
            dtype=np.float32,
        )

        expected = {2: [1, 0]}
        assert greedy_nmm_numpy(preds, "IOU", 0.5) == expected
        assert greedy_nmm_numba(preds, "IOU", 0.5) == expected
        assert greedy_nmm_numpy(preds, "IOS", 0.5) == expected
        assert greedy_nmm_numba(preds, "IOS", 0.5) == expected

    def test_nmm_parity(self) -> None:
        """Test numba and numpy NMM parity."""
        from sahi.postprocess._numba_backend import nmm_numba
        from sahi.postprocess._numpy_backend import nmm_numpy

        preds = np.array(PREDS_NMM, dtype=np.float32)
        assert nmm_numpy(preds, "IOU", 0.1) == nmm_numba(preds, "IOU", 0.1)

    def test_nms_ios_parity(self) -> None:
        """Test numba and numpy NMS IOS metric parity."""
        from sahi.postprocess._numba_backend import nms_numba
        from sahi.postprocess._numpy_backend import nms_numpy

        preds = np.array(
            [
                make_pred(0, 0, 100, 100, 0.9, 1),
                make_pred(10, 10, 20, 20, 0.8, 1),
            ],
            dtype=np.float32,
        )
        assert nms_numpy(preds, "IOS", 0.5) == nms_numba(preds, "IOS", 0.5)

    def test_random_parity(self) -> None:
        """Test numpy and numba parity on random data."""
        from sahi.postprocess._numba_backend import greedy_nmm_numba, nms_numba
        from sahi.postprocess._numpy_backend import greedy_nmm_numpy, nms_numpy

        rng = np.random.RandomState(42)
        n = 50
        x1 = rng.uniform(0, 100, n).astype(np.float32)
        y1 = rng.uniform(0, 100, n).astype(np.float32)
        x2 = x1 + rng.uniform(5, 30, n).astype(np.float32)
        y2 = y1 + rng.uniform(5, 30, n).astype(np.float32)
        scores = rng.uniform(0.1, 1.0, n).astype(np.float32)
        cats = rng.choice([0, 1], n).astype(np.float32)
        preds = np.stack([x1, y1, x2, y2, scores, cats], axis=1)

        assert nms_numpy(preds, "IOU", 0.5) == nms_numba(preds, "IOU", 0.5)
        assert greedy_nmm_numpy(preds, "IOU", 0.3) == greedy_nmm_numba(preds, "IOU", 0.3)


# ===========================================================================
# Torch parity tests (skipped without torch)
# ===========================================================================


class TestTorchParity:
    """Test torch tensor compatibility."""

    @pytest.fixture(autouse=True)
    def _skip_no_torch(self) -> None:
        """Skip tests if torch is not installed."""
        pytest.importorskip("torch")

    def _to_tensor(self, data: np.ndarray | list) -> Any:
        """Convert array to torch tensor.

        Args:
            data: Array or list to convert.

        Returns:
            Torch tensor.
        """
        import torch

        return torch.tensor(data, dtype=torch.float32)

    def test_nms_torch_input(self) -> None:
        """Test NMS with torch tensor input."""
        preds = self._to_tensor(PREDS_NMS).numpy()
        keep = nms(preds, match_metric="IOU", match_threshold=0.5)
        assert 0 in keep and 2 in keep
        assert 1 not in keep

    def test_numpy_torch_parity(self) -> None:
        """Test numpy and torch implementation parity."""
        test_cases: list[tuple[Any, Any, dict[str, Any]]] = [
            (PREDS_NMS, nms, {"match_metric": "IOU", "match_threshold": 0.5}),
            (PREDS_BATCHED_NMS, batched_nms, {"match_metric": "IOU", "match_threshold": 0.5}),
            (PREDS_NMM, nmm, {"match_metric": "IOU", "match_threshold": 0.1}),
            (PREDS_NMM, greedy_nmm, {"match_metric": "IOU", "match_threshold": 0.1}),
            (PREDS_NMM, batched_greedy_nmm, {"match_metric": "IOU", "match_threshold": 0.1}),
            (PREDS_BATCHED_NMM, batched_nmm, {"match_metric": "IOU", "match_threshold": 0.1}),
        ]
        for preds_data, func, kwargs in test_cases:
            np_result = func(np.array(preds_data, dtype=np.float32), **kwargs)
            torch_result = func(self._to_tensor(preds_data).numpy(), **kwargs)
            assert np_result == torch_result, f"{func.__name__}: mismatch"
