"""Postprocessing backend selection and auto-detection.

Usage:
    from sahi.postprocess.backends import set_postprocess_backend, get_postprocess_backend

    set_postprocess_backend("numba")   # force numba
    set_postprocess_backend("auto")    # auto-detect best available
"""

import sys
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

from sahi.utils.import_utils import is_available

VALID_BACKENDS = ("auto", "numpy", "numba", "torchvision")

# Below this many boxes the torchvision backend builds the IoU/IoS matrix and
# runs NMS on the CPU instead of the GPU.
GPU_MATRIX_MIN_BOXES = 1024

_backend: str = "auto"
_device: ContextVar[str | None] = ContextVar("postprocess_device", default=None)
_resolved_cache: str | None = None
_auto_numba_available: bool | None = None


def set_postprocess_backend(name: str) -> None:
    """Set the postprocessing backend.

    Call once at startup before running any inference.  This function is
    **not** thread-safe.

    Args:
        name: One of "auto", "numpy", "numba", "torchvision".
    """
    global _backend, _resolved_cache, _auto_numba_available
    if name not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {name!r}. Choose from {VALID_BACKENDS}")
    _backend = name
    _resolved_cache = None  # force re-resolve
    _auto_numba_available = None
    # Invalidate the dispatch function cache in combine module
    try:
        from sahi.postprocess.combine import _dispatch_cache

        _dispatch_cache.clear()
    except ImportError:
        pass
    tv_backend = sys.modules.get("sahi.postprocess._torchvision_backend")
    if tv_backend is not None:
        tv_backend._best_device.cache_clear()


def get_postprocess_backend() -> str:
    """Return the currently configured backend name (may be "auto")."""
    return _backend


def resolve_backend() -> str:
    """Resolve "auto" to a concrete backend, caching the result.

    When the backend is set to "auto", detection follows this priority:

    1. **torchvision** -- selected if torchvision is installed and a GPU is
       available, either CUDA or Apple MPS (GPU-accelerated NMS).
    2. **numba** -- selected if the numba package is installed (JIT-compiled
       loops, faster than pure numpy for large prediction counts).
    3. **numpy** -- always available as the fallback (pure numpy,
       no extra dependencies).

    With "auto", greedy NMM and IOS NMS on small inputs still run on numba
    when it is installed, see ``resolve_operation_backend``.

    If the backend was explicitly set via ``set_postprocess_backend``, that
    value is returned directly without auto-detection.

    Returns:
        One of "numpy", "numba", or "torchvision".
    """
    global _resolved_cache
    if _resolved_cache is not None:
        return _resolved_cache

    if _backend != "auto":
        _resolved_cache = _backend
        return _backend

    # Auto-detect: prefer torchvision on CUDA/MPS, then numba, then numpy
    if is_available("torchvision"):
        try:
            import torch

            # torch.mps.is_available() only exists from torch 2.5; torch.backends.mps
            # has been the stable entry point since 1.12 and is False on non-Apple builds.
            if torch.cuda.is_available() or torch.backends.mps.is_available():
                _resolved_cache = "torchvision"
                return _resolved_cache
        except ImportError:
            pass

    if is_available("numba"):
        _resolved_cache = "numba"
        return _resolved_cache

    _resolved_cache = "numpy"
    return _resolved_cache


def resolve_operation_backend(func_type: str, match_metric: str, num_predictions: int) -> str:
    """Resolve the backend that runs one postprocessing operation.

    Same as ``resolve_backend``, except that when "auto" resolved to
    torchvision and numba is installed, greedy NMM and IOS NMS on fewer than
    ``GPU_MATRIX_MIN_BOXES`` predictions run on numba. Below that size the
    torchvision backend runs both on the CPU with the numpy loops, and numba
    is about 2 to 6 times faster there. Larger inputs use the GPU matrix and
    stay on torchvision, as do IOU NMS (``torchvision.ops.nms``) and NMM.

    Args:
        func_type: The operation, one of "nms", "greedy_nmm" or "nmm".
        match_metric: The overlap metric, "IOU" or "IOS".
        num_predictions: Number of predictions the operation runs on.

    Returns:
        One of "numpy", "numba", or "torchvision".
    """
    global _auto_numba_available
    backend = resolve_backend()
    if backend != "torchvision" or _backend != "auto":
        return backend
    # a model on the CPU gets what a machine without a GPU gets
    on_cpu = (get_postprocess_device() or "").startswith("cpu")
    gpu_op = (
        num_predictions >= GPU_MATRIX_MIN_BOXES or func_type == "nmm" or (func_type, match_metric) == ("nms", "IOU")
    )
    if gpu_op and not on_cpu:
        return backend
    if _auto_numba_available is None:
        _auto_numba_available = is_available("numba")
    return "numba" if _auto_numba_available else "numpy" if on_cpu else backend


@contextmanager
def postprocess_device(device: object) -> Generator[None]:
    """Run the postprocessing inside on ``device``, the device of the model. ``None`` picks the best one."""
    token = _device.set(None if device is None else str(device))
    try:
        yield
    finally:
        _device.reset(token)


def get_postprocess_device() -> str | None:
    """Return the device set with ``postprocess_device``, or None to pick the best one."""
    return _device.get()


def disable_auto_numba() -> None:
    """Stop "auto" from picking numba, for example when it fails to import."""
    global _auto_numba_available
    _auto_numba_available = False
