"""Tests for NMS/NMM postprocessing and backend registry."""

import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from sahi.postprocess import backends, combine
from sahi.postprocess._sparse_backend import SPARSE_MIN_BOXES
from sahi.postprocess.backends import GPU_MATRIX_MIN_BOXES, get_postprocess_backend, set_postprocess_backend
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    LSNMSPostprocess,
    NMMPostprocess,
    NMSPostprocess,
    RotatedNMSPostprocess,
    batched_greedy_nmm,
    batched_nmm,
    batched_nms,
    greedy_nmm,
    nmm,
    nms,
)
from sahi.prediction import ObjectPrediction

BACKENDS = ["numpy"] + [name for name in ("numba", "torchvision") if importlib.util.find_spec(name)]

NMS_PREDS = [[0, 0, 10, 10, 0.9, 1], [1, 1, 9, 9, 0.8, 1], [100, 100, 110, 110, 0.7, 1]]
NMM_PREDS = [[0, 0, 20, 20, 0.95, 1], [2, 2, 10, 10, 0.5, 1], [5, 5, 15, 15, 0.4, 1]]
# a small box fully inside a large one: IoU = 0.01, IoS = 1
INSIDE = [[0, 0, 100, 100, 0.9, 1], [10, 10, 20, 20, 0.8, 1]]
IDENTICAL = [[0, 0, 10, 10, 0.7, 1], [0, 0, 10, 10, 0.8, 1], [0, 0, 10, 10, 0.9, 1]]
APART = [[0, 0, 10, 10, 0.9, 1], [50, 50, 60, 60, 0.8, 1], [100, 100, 110, 110, 0.7, 1]]
# IoU = 100 / 200 and IoS = 1
HALF = [[0, 0, 10, 10, 0.9, 1], [0, 0, 10, 20, 0.8, 1]]
# IoU(A, B) = IoU(B, C) = 1/3 and IoU(A, C) = 0
CHAIN = [[0, 0, 10, 10, 0.9, 1], [5, 0, 15, 10, 0.8, 1], [10, 0, 20, 10, 0.7, 1]]
SINGLE = [[0, 0, 10, 10, 0.9, 1]]


@pytest.fixture(params=BACKENDS)
def backend(request: pytest.FixtureRequest) -> Iterator[str]:
    """Pin each available backend in turn."""
    original = get_postprocess_backend()
    set_postprocess_backend(request.param)
    yield request.param
    set_postprocess_backend(original)


@pytest.fixture
def restore_backend() -> Iterator[None]:
    original = get_postprocess_backend()
    yield
    set_postprocess_backend(original)


@pytest.mark.parametrize(
    ("func", "preds", "match_metric", "match_threshold", "expected"),
    [
        pytest.param(nms, [], "IOU", 0.5, [], id="nms-empty"),
        pytest.param(nms, SINGLE, "IOU", 0.5, [0], id="nms-single"),
        pytest.param(nms, NMS_PREDS, "IOU", 0.5, [0, 2], id="nms"),
        pytest.param(nms, NMS_PREDS, "IOU", 0.99, [0, 1, 2], id="nms-high-threshold"),
        pytest.param(nms, IDENTICAL, "IOU", 0.5, [2], id="nms-identical"),
        pytest.param(nms, APART, "IOU", 0.5, [0, 1, 2], id="nms-apart"),
        pytest.param(nms, INSIDE, "IOU", 0.5, [0, 1], id="nms-inside-iou"),
        pytest.param(nms, INSIDE, "IOS", 0.5, [0], id="nms-inside-ios"),
        pytest.param(nms, HALF, "IOU", 0.5, [0], id="nms-iou-at-threshold"),
        # equal scores: the box that sorts first by coordinates is kept
        pytest.param(nms, [[1, 0, 11, 10, 0.9, 1], [0, 0, 10, 10, 0.9, 1]], "IOU", 0.5, [1], id="nms-tie"),
        # scores that are only equal once cast to float32
        pytest.param(
            nms, [[1, 0, 11, 10, 0.9, 1], [0, 0, 10, 10, 0.9 + 1e-9, 1]], "IOU", 0.5, [1], id="nms-float32-tie"
        ),
        pytest.param(nms, [[0, 0, 10, 10, 0.9, 1], [1, 1, 11, 11, 0.9, 1]], "IOS", 0.99, [0, 1], id="nms-tie-ios"),
        pytest.param(batched_nms, [], "IOU", 0.5, [], id="batched-nms-empty"),
        pytest.param(
            batched_nms,
            [[0, 0, 10, 10, 0.9, 1], [1, 1, 9, 9, 0.8, 2], [0, 0, 10, 10, 0.85, 1]],
            "IOU",
            0.5,
            [0, 1],
            id="batched-nms",
        ),
        pytest.param(
            batched_nms,
            [*INSIDE, [0, 0, 100, 100, 0.7, 2], [10, 10, 20, 20, 0.6, 2]],
            "IOS",
            0.5,
            [0, 2],
            id="batched-nms-ios",
        ),
        pytest.param(greedy_nmm, [], "IOU", 0.5, {}, id="greedy-empty"),
        pytest.param(greedy_nmm, SINGLE, "IOU", 0.5, {0: []}, id="greedy-single"),
        pytest.param(greedy_nmm, NMM_PREDS, "IOU", 0.1, {0: [1, 2]}, id="greedy"),
        pytest.param(greedy_nmm, NMM_PREDS, "IOU", 0.5, {0: [], 1: [], 2: []}, id="greedy-high-threshold"),
        pytest.param(greedy_nmm, INSIDE, "IOS", 0.5, {0: [1]}, id="greedy-inside-ios"),
        # merged indices come in score order
        pytest.param(greedy_nmm, IDENTICAL, "IOU", 0.5, {2: [1, 0]}, id="greedy-merge-order-iou"),
        pytest.param(greedy_nmm, IDENTICAL, "IOS", 0.5, {2: [1, 0]}, id="greedy-merge-order-ios"),
        pytest.param(greedy_nmm, CHAIN, "IOU", 0.3, {0: [1], 2: []}, id="greedy-chain"),
        pytest.param(nmm, [], "IOU", 0.5, {}, id="nmm-empty"),
        pytest.param(nmm, SINGLE, "IOU", 0.5, {0: []}, id="nmm-single"),
        pytest.param(nmm, NMM_PREDS, "IOU", 0.1, {0: [1, 2]}, id="nmm"),
        pytest.param(nmm, INSIDE, "IOS", 0.5, {0: [1]}, id="nmm-inside-ios"),
        pytest.param(nmm, IDENTICAL, "IOU", 0.5, {2: [0, 1]}, id="nmm-merge-order"),
        pytest.param(nmm, CHAIN, "IOU", 0.3, {0: [1, 2]}, id="nmm-transitive"),
        pytest.param(batched_greedy_nmm, [], "IOU", 0.1, {}, id="batched-greedy-empty"),
        pytest.param(batched_greedy_nmm, NMM_PREDS, "IOU", 0.1, {0: [1, 2]}, id="batched-greedy"),
        pytest.param(batched_nmm, [], "IOU", 0.1, {}, id="batched-nmm-empty"),
        pytest.param(
            batched_nmm,
            [[0, 0, 20, 20, 0.95, 1], [2, 2, 10, 10, 0.5, 2], [3, 3, 11, 11, 0.4, 2]],
            "IOU",
            0.1,
            {0: [], 1: [2]},
            id="batched-nmm",
        ),
    ],
)
def test_postprocess_functions(
    backend: str, func: Callable, preds: list, match_metric: str, match_threshold: float, expected: Any
) -> None:
    """Every backend gives the same exact result for each case."""
    predictions = np.array(preds, dtype=np.float64).reshape(-1, 6)
    assert func(predictions, match_metric=match_metric, match_threshold=match_threshold) == expected
    assert func(predictions.astype(np.float32), match_metric=match_metric, match_threshold=match_threshold) == expected


@pytest.mark.parametrize(
    "n", [50, GPU_MATRIX_MIN_BOXES + 100, SPARSE_MIN_BOXES], ids=["small", "gpu-matrix-size", "sparse-size"]
)
def test_backends_agree_on_random_input(n: int, restore_backend: None) -> None:
    """Random inputs give the numpy result on every backend, also at the GPU matrix and sparse sizes."""
    rng = np.random.default_rng(42)
    x1, y1 = rng.uniform(0, 300, n), rng.uniform(0, 300, n)
    w, h = rng.uniform(5, 30, n), rng.uniform(5, 30, n)
    preds = np.stack([x1, y1, x1 + w, y1 + h, rng.uniform(0.1, 1, n), rng.choice([0, 1], n)], axis=1)
    results = {}
    for name in BACKENDS:
        set_postprocess_backend(name)
        results[name] = [
            func(preds, match_metric=metric, match_threshold=0.3)
            for func in (nms, greedy_nmm, nmm)
            for metric in ("IOU", "IOS")
        ]
    for name in BACKENDS:
        assert results[name] == results["numpy"], name

    from sahi.postprocess import _numpy_backend
    from sahi.postprocess._numpy_backend import compute_metric_matrix

    boxes = preds[:50, :4]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for metric in ("IOU", "IOS"):
        matrix = compute_metric_matrix(boxes, areas, metric)
        np.testing.assert_allclose(np.diag(matrix), 1, rtol=1e-6)
        # above _MAX_FULL_MATRIX boxes the rows are computed in batches, with the same result
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_numpy_backend, "_MAX_FULL_MATRIX", 7)
            np.testing.assert_array_equal(compute_metric_matrix(boxes, areas, metric), matrix)


def _object_predictions(preds: list) -> list[ObjectPrediction]:
    return [ObjectPrediction(bbox=p[:4], score=p[4], category_id=int(p[5]), category_name=str(p[5])) for p in preds]


@pytest.mark.parametrize(
    ("postprocess", "preds", "expected"),
    [
        pytest.param(NMSPostprocess(0.5, "IOU"), NMS_PREDS, [[0, 0, 10, 10], [100, 100, 110, 110]], id="nms"),
        pytest.param(NMSPostprocess(0.5, "IOU"), SINGLE, [[0, 0, 10, 10]], id="nms-single"),
        pytest.param(
            NMSPostprocess(0.5, "IOU", class_agnostic=False),
            [[0, 0, 10, 10, 0.9, 1], [1, 1, 9, 9, 0.8, 2], [0, 0, 10, 10, 0.85, 1]],
            [[0, 0, 10, 10], [1, 1, 9, 9]],
            id="nms-class-aware",
        ),
        pytest.param(NMMPostprocess(0.1, "IOU"), NMM_PREDS, [[0, 0, 20, 20]], id="nmm"),
        pytest.param(GreedyNMMPostprocess(0.1, "IOU"), NMM_PREDS, [[0, 0, 20, 20]], id="greedy"),
        # a box whose overlap equals the threshold is merged, not dropped
        pytest.param(
            NMMPostprocess(0.5, "IOS"), [SINGLE[0], [5, 0, 15, 10, 0.8, 1]], [[0, 0, 15, 10]], id="nmm-ios-eq"
        ),
        pytest.param(NMMPostprocess(0.5, "IOU"), HALF, [[0, 0, 10, 20]], id="nmm-iou-eq"),
        pytest.param(
            GreedyNMMPostprocess(0.5, "IOS"), [SINGLE[0], [5, 0, 15, 10, 0.8, 1]], [[0, 0, 15, 10]], id="greedy-ios-eq"
        ),
        pytest.param(GreedyNMMPostprocess(0.5, "IOU"), HALF, [[0, 0, 10, 20]], id="greedy-iou-eq"),
        # a box that only matches another merged box is merged into the keeper, not dropped
        pytest.param(NMMPostprocess(0.3, "IOU"), CHAIN, [[0, 0, 20, 10]], id="nmm-transitive"),
        pytest.param(
            NMMPostprocess(0.3, "IOU", class_agnostic=False), CHAIN, [[0, 0, 20, 10]], id="nmm-transitive-class-aware"
        ),
        # both boxes match the first one, so both merge even after the first merge has grown it
        pytest.param(
            GreedyNMMPostprocess(0.5, "IOS"),
            [[0, 0, 10, 10, 0.9, 1], [0, 0, 10, 100, 0.8, 1], [0, 0, 100, 10, 0.7, 1]],
            [[0, 0, 100, 100]],
            id="greedy-merges-every-match",
        ),
    ]
    + [
        pytest.param(cls(class_agnostic=agnostic), [], [], id=f"{cls.__name__}-empty-{agnostic}")
        for cls in (NMSPostprocess, RotatedNMSPostprocess, NMMPostprocess, GreedyNMMPostprocess)
        for agnostic in (True, False)
    ],
)
def test_postprocess_classes(postprocess: Callable, preds: list, expected: list) -> None:
    assert [p.bbox.to_xyxy() for p in postprocess(_object_predictions(preds))] == expected


def _rotated_prediction(x: float, y: float, length: float, score: float, category_id: int = 0) -> ObjectPrediction:
    """A box of width 10 that starts at x, y and goes down to the right at 45 degrees."""
    along, across = length / 2**0.5, 10 / 2**0.5
    corners = [x, y, x + along, y + along, x + along - across, y + along + across, x - across, y + across]
    return ObjectPrediction(
        score=score, category_id=category_id, segmentation=[corners], full_shape=[1000, 1000], category_name="ship"
    )


@pytest.mark.parametrize(
    ("other", "match_metric", "match_threshold", "class_agnostic", "expected"),
    [
        # 4 away from the first box, while the upright boxes around the two have IoS = 0.74 and IoU = 0.59
        pytest.param((220, 200, 100, 0.8), "IOS", 0.5, True, [0.9, 0.8], id="side-by-side-ios"),
        pytest.param((220, 200, 100, 0.8), "IOU", 0.5, True, [0.9, 0.8], id="side-by-side-iou"),
        pytest.param((201, 200, 100, 0.8), "IOS", 0.5, True, [0.9], id="same-object"),
        pytest.param((201, 200, 100, 0.95), "IOS", 0.5, True, [0.95], id="same-object-higher-score"),
        pytest.param((201, 200, 100, 0.8, 1), "IOS", 0.5, False, [0.9, 0.8], id="other-class"),
        pytest.param((201, 200, 100, 0.8, 1), "IOS", 0.5, True, [0.9], id="class-agnostic"),
        # the first 40 of the object, cut there by a slice border: IoS = 1 and IoU = 0.4
        pytest.param((200, 200, 40, 0.8), "IOS", 0.5, True, [0.9], id="piece-ios"),
        pytest.param((200, 200, 40, 0.8), "IOU", 0.5, True, [0.9, 0.8], id="piece-iou"),
        pytest.param((200, 200, 40, 0.8), "IOU", 0.39, True, [0.9], id="piece-iou-low-threshold"),
        # a threshold of zero matches every pair, like in the other postprocess classes
        pytest.param((600, 600, 100, 0.8), "IOS", 0.0, True, [0.9], id="match-all"),
    ],
)
def test_rotated_nms_compares_the_rotated_boxes(
    other: tuple, match_metric: str, match_threshold: float, class_agnostic: bool, expected: list
) -> None:
    predictions = [_rotated_prediction(200, 200, 100, 0.9), _rotated_prediction(*other)]
    postprocess = RotatedNMSPostprocess(match_threshold, match_metric, class_agnostic)
    assert [p.score.value for p in postprocess(predictions)] == expected


@pytest.mark.parametrize("match_metric", ["IOU", "IOS"])
def test_rotated_nms_matches_nms_on_upright_boxes(match_metric: str) -> None:
    """Without a mask, or with one that is an upright box, the result is the one of NMSPostprocess."""
    rng = np.random.default_rng(0)
    corners = rng.integers(0, 100, (200, 2))
    boxes = np.hstack([corners, corners + rng.integers(5, 40, (200, 2)), rng.uniform(0.1, 1, (200, 1))]).tolist()
    predictions = [
        ObjectPrediction(
            bbox=[x1, y1, x2, y2],
            score=score,
            category_id=i % 2,
            segmentation=[[x1, y1, x2, y1, x2, y2, x1, y2]] if i % 3 else None,
            full_shape=[200, 200],
        )
        for i, (x1, y1, x2, y2, score) in enumerate(boxes)
    ]
    for class_agnostic in (True, False):
        expected = NMSPostprocess(0.3, match_metric, class_agnostic)(predictions)
        kept = RotatedNMSPostprocess(0.3, match_metric, class_agnostic)(predictions)
        assert [id(p) for p in kept] == [id(p) for p in expected]


def test_postprocess_match_metric_is_validated() -> None:
    """The metric is case insensitive, an unknown one raises."""
    assert NMSPostprocess(match_metric=" ios ").match_metric == "IOS"
    with pytest.raises(ValueError, match="Unknown match_metric"):
        NMSPostprocess(match_metric="DICE")


@pytest.mark.skipif(importlib.util.find_spec("lsnms") is not None, reason="lsnms is installed")
def test_lsnms_needs_lsnms() -> None:
    with pytest.raises(ModuleNotFoundError, match="lsnms"):
        LSNMSPostprocess()(_object_predictions(NMS_PREDS))


def test_backend_registry(restore_backend: None) -> None:
    """Every known name can be set and is resolved as is, an unknown one raises."""
    for name in ("numpy", "numba", "torchvision", "auto"):
        set_postprocess_backend(name)
        assert get_postprocess_backend() == name
    set_postprocess_backend("numpy")
    assert backends.resolve_backend() == "numpy"
    assert nms(np.array(NMS_PREDS, dtype=np.float32)) == [0, 2]
    set_postprocess_backend("auto")
    assert backends.resolve_backend() in ("numpy", "numba", "torchvision")
    with pytest.raises(ValueError, match="Unknown backend"):
        set_postprocess_backend("invalid_backend")
    # while combine is still being imported there is no dispatch cache to clear yet
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "sahi.postprocess.combine", None)
        set_postprocess_backend("numpy")
    assert backends.resolve_backend() == "numpy"


@pytest.mark.parametrize(
    ("torch_imports", "cuda", "mps", "numba", "expected"),
    [
        (True, True, False, False, "torchvision"),
        (True, False, True, False, "torchvision"),
        (True, False, False, True, "numba"),
        (True, False, False, False, "numpy"),
        # torchvision is installed but torch fails to import
        (False, True, False, True, "numba"),
    ],
)
def test_auto_resolves_backend(
    monkeypatch: pytest.MonkeyPatch,
    restore_backend: None,
    torch_imports: bool,
    cuda: bool,
    mps: bool,
    numba: bool,
    expected: str,
) -> None:
    """Auto picks torchvision on CUDA and on Apple MPS, then numba, then numpy."""
    import torch

    pytest.importorskip("torchvision")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    if not torch_imports:
        monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(backends, "is_available", lambda name: name == "torchvision" or (numba and name == "numba"))
    set_postprocess_backend("auto")
    assert backends.resolve_backend() == expected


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
@pytest.mark.parametrize("numba", [True, False], ids=["numba", "no-numba"])
def test_auto_on_gpu_operation_backend(
    monkeypatch: pytest.MonkeyPatch,
    restore_backend: None,
    func_type: str,
    match_metric: str,
    expected: str,
    numba: bool,
) -> None:
    """With "auto" on a GPU, small greedy NMM and IOS NMS run on numba if it is there; the rest stay on torchvision."""
    import torch

    pytest.importorskip("torchvision")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(backends, "is_available", lambda name: name == "torchvision" or (numba and name == "numba"))
    monkeypatch.setattr(backends, "NUMBA_WARMUP_BOXES", 0)
    set_postprocess_backend("auto")
    assert backends.resolve_backend() == "torchvision"
    small = backends.resolve_operation_backend(func_type, match_metric, GPU_MATRIX_MIN_BOXES - 1)
    assert small == (expected if numba else "torchvision")
    # from the GPU matrix cutoff on, every operation stays on torchvision
    assert backends.resolve_operation_backend(func_type, match_metric, GPU_MATRIX_MIN_BOXES) == "torchvision"


def test_auto_on_gpu_dispatches_greedy_nmm_to_numba(monkeypatch: pytest.MonkeyPatch, restore_backend: None) -> None:
    """The dispatcher calls the numba function for greedy NMM with "auto" on a GPU."""
    import torch

    pytest.importorskip("torchvision")
    pytest.importorskip("numba")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backends, "NUMBA_WARMUP_BOXES", 0)
    set_postprocess_backend("auto")
    assert combine._dispatch("greedy_nmm", "IOS", 100).__module__ == "sahi.postprocess._numba_backend"
    large = combine._dispatch("greedy_nmm", "IOS", GPU_MATRIX_MIN_BOXES)
    assert large.__module__ == "sahi.postprocess._torchvision_backend"
    assert combine._dispatch("nms", "IOU", 100).__module__ == "sahi.postprocess._torchvision_backend"


@pytest.mark.parametrize("gpu", [False, True])
def test_auto_starts_on_numpy(monkeypatch: pytest.MonkeyPatch, restore_backend: None, gpu: bool) -> None:
    """Auto loads numba only after enough boxes, a pinned numba is used from the start."""
    monkeypatch.setattr(backends, "is_available", lambda name: True)
    monkeypatch.setattr(backends, "resolve_backend", lambda: "torchvision" if gpu else "numba")
    monkeypatch.setattr(backends, "NUMBA_WARMUP_BOXES", 1000)
    set_postprocess_backend("auto")
    assert [backends.resolve_operation_backend("greedy_nmm", "IOS", 500) for _ in range(3)] == ["numpy"] * 2 + ["numba"]
    set_postprocess_backend("numba")
    monkeypatch.setattr(backends, "resolve_backend", lambda: "numba")
    assert backends.resolve_operation_backend("greedy_nmm", "IOS", 500) == "numba"


def test_dispatch_when_numba_fails_to_import(monkeypatch: pytest.MonkeyPatch, restore_backend: None) -> None:
    """A broken numba falls back to torchvision under "auto", and raises when numba was asked for."""
    import torch

    pytest.importorskip("torchvision")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backends, "is_available", lambda name: name in ("torchvision", "numba"))
    real_import_module = importlib.import_module

    def import_module(name: str) -> Any:
        if name == "sahi.postprocess._numba_backend":
            raise ImportError("broken numba")
        return real_import_module(name)

    monkeypatch.setattr(combine.importlib, "import_module", import_module)
    monkeypatch.setattr(backends, "NUMBA_WARMUP_BOXES", 0)
    set_postprocess_backend("auto")
    assert combine._dispatch("greedy_nmm", "IOS", 100).__module__ == "sahi.postprocess._torchvision_backend"
    assert backends.resolve_operation_backend("greedy_nmm", "IOS", 100) == "torchvision"

    set_postprocess_backend("numba")
    with pytest.raises(ImportError, match="broken numba"):
        combine._dispatch("nms", "IOU", 100)


@pytest.mark.parametrize("name", ["numpy", "numba", "torchvision"])
def test_pinned_backend_runs_every_operation(name: str, restore_backend: None) -> None:
    """A backend set explicitly runs every operation, whatever the metric."""
    set_postprocess_backend(name)
    for func_type in ("nms", "greedy_nmm", "nmm"):
        for match_metric in ("IOU", "IOS"):
            for num_predictions in (100, GPU_MATRIX_MIN_BOXES):
                assert backends.resolve_operation_backend(func_type, match_metric, num_predictions) == name


def test_torchvision_runs_on_the_device_of_the_model() -> None:
    """Inside postprocess_device the torchvision backend uses that device, and picks the best one again after."""
    pytest.importorskip("torchvision")
    from sahi.postprocess._torchvision_backend import _best_device, _get_device
    from sahi.postprocess.backends import postprocess_device

    with postprocess_device("CPU"):
        assert _get_device() == "cpu"
    assert _get_device() == _best_device()


def test_stitch_prefers_whole_boxes_and_joins_the_remaining_pieces() -> None:
    """A cut box goes when a whole box covers it, and pieces that no whole box covers become one box."""
    from sahi.postprocess.combine import StitchPostprocess

    def box(bbox: list, score: float, is_cut: bool, category_id: int = 0) -> ObjectPrediction:
        prediction = ObjectPrediction(bbox=bbox, score=score, category_id=category_id, category_name=str(category_id))
        prediction.is_cut = is_cut
        return prediction

    predictions = [
        box([0, 0, 100, 100], 0.5, False),
        box([0, 0, 60, 100], 0.9, True),  # covered by the box above
        box([0, 0, 60, 100], 0.8, True, category_id=1),  # same place, other class
        box([200, 0, 300, 50], 0.7, True),
        box([240, 0, 400, 50], 0.6, True),  # the other piece of the box above
    ]

    def result(class_agnostic: bool) -> list:
        return sorted(
            (p.bbox.to_xyxy(), p.score.value) for p in StitchPostprocess(class_agnostic=class_agnostic)(predictions)
        )

    joined = ([200, 0, 400, 50], 0.7)
    assert result(class_agnostic=False) == [([0, 0, 60, 100], 0.8), ([0, 0, 100, 100], 0.5), joined]
    assert result(class_agnostic=True) == [([0, 0, 100, 100], 0.5), joined]
    assert StitchPostprocess()([]) == []
    assert [p.is_cut for p in StitchPostprocess(class_agnostic=True)(predictions)] == [False, True]


@pytest.mark.parametrize("merged_early", [False, True])
@pytest.mark.parametrize("vertical", [False, True])
def test_stitch_joins_long_objects_across_slices(vertical: bool, merged_early: bool) -> None:
    """Pieces that continue in the next slice become one box, also when they share only a small part."""
    from sahi.postprocess.combine import StitchPostprocess

    def piece(start: int, end: int, top: int, cut_start: bool, cut_end: bool, score: float) -> ObjectPrediction:
        box: list[float] = [start, top, end, top + 8]
        sides = (cut_start, False, cut_end, False)
        if vertical:
            box = [top, start, top + 8, end]
            sides = (False, cut_start, False, cut_end)
        prediction = ObjectPrediction(bbox=box, score=score, category_id=0, category_name="0")
        prediction.is_cut, prediction.cut_sides = True, sides
        return prediction

    predictions = [
        piece(20, 320, 300, False, True, 0.7),
        piece(256, 576, 301, True, True, 0.9),
        piece(512, 700, 300, True, False, 0.8),
        # another long object right next to it stays separate
        piece(20, 320, 312, False, True, 0.6),
        piece(256, 576, 312, True, True, 0.5),
        # overlaps the piece before it, but is not cut where that one goes on
        piece(560, 800, 312, False, True, 0.4),
    ]
    if merged_early:  # as merge_buffer_length does
        predictions = StitchPostprocess()(predictions[:2]) + predictions[2:]
    order = [1, 0, 3, 2] if vertical else [0, 1, 2, 3]
    joined = {p.score.value: [p.bbox.to_xyxy()[i] for i in order] for p in StitchPostprocess()(predictions)}
    assert joined == {0.9: [20, 300, 700, 309], 0.6: [20, 312, 576, 320], 0.4: [560, 312, 800, 320]}
