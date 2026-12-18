"""Benchmark the postprocess backends (numpy, numba, torchvision) on synthetic boxes.

Times ``nms``, ``greedy_nmm`` and ``nmm`` from ``sahi.postprocess.combine`` with
every installed backend, for IOU and IOS, on seeded synthetic predictions, and
times the default ``"auto"`` setting next to them. A second table times the
default postprocess of ``get_sliced_prediction`` (``GreedyNMMPostprocess``,
IOS 0.5, per category) on ``ObjectPrediction`` lists. Every backend is called once
on each input before timing, so numba JIT compilation and CUDA initialisation
are not measured. All backends must return the same result; a mismatch is
reported in the table, and NMS results that keep the same boxes in another
order (boxes with equal scores) are marked as such.

Boxes imitate sliced inference output: objects spread over a large image, each
reported one to three times with small jitter, as overlapping tiles do.

Usage:
    python scripts/benchmark_postprocess_backends.py
    python scripts/benchmark_postprocess_backends.py --sizes 1000 5000 --repeats 20
"""

import argparse
import gc
import platform
import statistics
import time
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from sahi.postprocess import combine
from sahi.postprocess.backends import get_postprocess_backend, resolve_backend, set_postprocess_backend
from sahi.postprocess.combine import GreedyNMMPostprocess
from sahi.prediction import ObjectPrediction
from sahi.utils.import_utils import is_available

METHODS: dict[str, Callable[..., Any]] = {
    "nms": combine.nms,
    "greedy_nmm": combine.greedy_nmm,
    "nmm": combine.nmm,
}


def make_predictions(num_boxes: int, seed: int = 0) -> np.ndarray:
    """Return an ``(num_boxes, 6)`` float32 array ``[x1, y1, x2, y2, score, category_id]``.

    The image side grows with ``sqrt(num_boxes)`` so the density of objects, and
    the number of neighbours per box, stays about the same at every size.
    """
    rng = np.random.default_rng(seed)
    side = 64.0 * np.sqrt(num_boxes)
    copies = rng.integers(1, 4, size=num_boxes)  # 1-3 detections per object
    num_objects = int(np.searchsorted(np.cumsum(copies), num_boxes)) + 1
    centers = rng.uniform(0, side, size=(num_objects, 2))
    sizes = rng.uniform(8, 48, size=(num_objects, 2))
    owner = np.repeat(np.arange(num_objects), copies[:num_objects])[:num_boxes]
    jitter = rng.normal(0, 2.0, size=(num_boxes, 4))
    xy1 = centers[owner] - sizes[owner] / 2 + jitter[:, :2]
    xy2 = centers[owner] + sizes[owner] / 2 + jitter[:, 2:]
    scores = rng.uniform(0.05, 1.0, size=num_boxes)
    category_ids = rng.integers(0, 3, size=num_boxes)
    predictions = np.column_stack([xy1, xy2, scores, category_ids]).astype(np.float32)
    return predictions[rng.permutation(num_boxes)]


def canonical(result: list[int] | dict[int, list[int]]) -> Any:
    """Return a comparable form of a backend result."""
    if isinstance(result, dict):
        return sorted((k, sorted(v)) for k, v in result.items())
    return list(result)


def time_call(func: Callable[[], Any], repeats: int, min_seconds: float) -> tuple[float, float]:
    """Return median and p95 in milliseconds over at least ``repeats`` runs.

    The garbage collector is run before each call and kept off during it, so a
    collection triggered by earlier allocations does not land inside a sample.
    """
    samples: list[float] = []
    start = time.perf_counter()
    try:
        while len(samples) < repeats or (time.perf_counter() - start < min_seconds and len(samples) < 10 * repeats):
            gc.collect()
            gc.disable()
            t0 = time.perf_counter()
            func()
            samples.append((time.perf_counter() - t0) * 1000.0)
            gc.enable()
    finally:
        gc.enable()
    samples.sort()
    p95 = samples[min(len(samples) - 1, round(0.95 * (len(samples) - 1)))]
    return statistics.median(samples), p95


def environment() -> list[str]:
    """Describe the package versions and the kind of accelerator."""
    import sahi

    lines = [
        f"- Python {platform.python_version()}, {platform.system()} {platform.machine()}",
        f"- sahi {sahi.__version__}, numpy {np.__version__}",
    ]
    if is_available("numba"):
        import numba

        lines.append(f"- numba {numba.__version__}")
    if is_available("torchvision"):
        import torch
        import torchvision

        gpu = "none"
        if torch.cuda.is_available():
            gpu = "CUDA"
        elif torch.backends.mps.is_available():
            gpu = "Apple MPS"
        lines.append(f"- torch {torch.__version__}, torchvision {torchvision.__version__}, GPU: {gpu}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[200, 500, 1000, 1500, 2000, 5000, 10000, 20000])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--metrics", nargs="+", default=["IOU", "IOS"], choices=["IOU", "IOS"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=7, help="minimum timed runs per cell")
    parser.add_argument("--min-seconds", type=float, default=0.5, help="keep repeating until this much time passed")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    original = get_postprocess_backend()
    set_postprocess_backend("auto")
    auto = resolve_backend()

    backends = ["numpy"]
    if is_available("numba"):
        backends.append("numba")
    if is_available("torchvision"):
        backends.append("torchvision")

    print("\n".join(environment()))
    print(f'- `"auto"` resolves to: **{auto}** (`resolve_backend()`)')
    print(f"- threshold {args.threshold}, class-agnostic, seed {args.seed}; median / p95 in ms\n")

    header = ["method", "metric", "boxes", *backends, "auto", "fastest", "auto / fastest"]
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---"] * 3 + ["---:"] * (len(header) - 3)) + " |")

    try:
        for method in args.methods:
            for metric in args.metrics:
                for size in args.sizes:
                    call = partial(
                        METHODS[method],
                        make_predictions(size, args.seed),
                        match_metric=metric,
                        match_threshold=args.threshold,
                    )
                    cells = time_backends(call, backends, args.repeats, args.min_seconds)
                    print("| " + " | ".join([method, metric, str(size), *cells]) + " |", flush=True)

        print(
            "\nDefault postprocess of `get_sliced_prediction`: `GreedyNMMPostprocess(match_threshold=0.5, "
            'match_metric="IOS", class_agnostic=False)` on `ObjectPrediction` lists (3 categories)\n'
        )
        header = ["boxes", *backends, "auto", "fastest", "auto / fastest"]
        print("| " + " | ".join(header) + " |")
        print("| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |")
        postprocess = GreedyNMMPostprocess(match_threshold=0.5, match_metric="IOS", class_agnostic=False)
        for size in args.sizes:
            object_predictions = to_object_predictions(make_predictions(size, args.seed))
            cells = time_backends(
                partial(postprocess, object_predictions), backends, args.repeats, args.min_seconds, canonical_objects
            )
            print("| " + " | ".join([str(size), *cells]) + " |", flush=True)
    finally:
        set_postprocess_backend(original)


def time_backends(
    call: Callable[[], Any],
    backends: list[str],
    repeats: int,
    min_seconds: float,
    to_comparable: Callable[[Any], Any] = canonical,
) -> list[str]:
    """Time ``call`` with every backend and with "auto"; return the table cells."""
    medians: dict[str, float] = {}
    cells: list[str] = []
    reference = None
    mismatch: list[str] = []
    for backend in [*backends, "auto"]:
        set_postprocess_backend(backend)
        result = to_comparable(call())  # warm-up and result check
        if reference is None:
            reference = result
        elif result != reference:
            same_set = sorted(map(str, result)) == sorted(map(str, reference))
            mismatch.append(f"{backend}: order of equal scores" if same_set else backend)
        median, p95 = time_call(call, repeats, min_seconds)
        medians[backend] = median
        cells.append(f"{median:.2f} / {p95:.2f}")
    auto_median = medians.pop("auto")
    fastest = min(medians, key=medians.__getitem__)
    note = f" (differs: {', '.join(mismatch)})" if mismatch else ""
    return [*cells, fastest + note, f"{auto_median / medians[fastest]:.2f}x"]


def to_object_predictions(predictions: np.ndarray) -> list[ObjectPrediction]:
    """Convert a predictions array to ``ObjectPrediction`` objects."""
    return [
        ObjectPrediction(
            bbox=row[:4].tolist(),
            category_id=int(row[5]),
            category_name=str(int(row[5])),
            score=float(row[4]),
        )
        for row in predictions
    ]


def canonical_objects(object_predictions: list[ObjectPrediction]) -> Any:
    """Return a comparable form of a postprocess result."""
    return [(*op.bbox.to_xyxy(), op.score.value, op.category.id) for op in object_predictions]


if __name__ == "__main__":
    main()
