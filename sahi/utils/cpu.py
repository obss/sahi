"""PyTorch settings that make predictions on the CPU faster."""

import os
import platform
import sys
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

FAST_CORES = Path("/sys/devices/cpu_core/cpus")
# without oneDNN more threads than this make PyTorch slower again
THREADS_WITHOUT_ONEDNN = 8


def fast_core_count() -> int | None:
    """Number of performance cores this process may use, or None when all cores of the CPU are the same.

    Linux lists them for Intel CPUs that also have slower efficiency cores.
    """
    if not FAST_CORES.is_file():
        return None
    allowed = os.sched_getaffinity(0)
    cores = set()
    for part in FAST_CORES.read_text().strip().split(","):
        first, _, last = part.partition("-")
        for cpu in range(int(first), int(last or first) + 1):
            if cpu in allowed:
                # two hyper-threads of one core have the same siblings
                cores.add(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text())
    return len(cores) or None


@lru_cache(maxsize=1)
def onednn_is_slow() -> bool:
    """Time a small convolution with and without oneDNN, which is much slower on some ARM CPUs."""
    import torch

    if sys.platform != "linux" or platform.machine() != "aarch64" or not torch.backends.mkldnn.is_available():
        return False
    image, kernel = torch.rand(1, 128, 40, 40), torch.rand(128, 128, 1, 1)
    threads, enabled = torch.get_num_threads(), torch.backends.mkldnn.enabled
    best = {}
    try:
        # Ultralytics leaves PyTorch on one thread until its first prediction, which would hide the difference
        torch.set_num_threads(min(len(os.sched_getaffinity(0)), THREADS_WITHOUT_ONEDNN))
        for use in (True, False):
            torch.backends.mkldnn.enabled = use
            times = []
            for _ in range(10):
                start = time.perf_counter()
                torch.nn.functional.conv2d(image, kernel)
                times.append(time.perf_counter() - start)
            best[use] = min(times)
    finally:
        torch.backends.mkldnn.enabled = enabled
        torch.set_num_threads(threads)
    return best[True] > 1.5 * best[False]


def speed_up_cpu(device: object, model_path: str | None) -> Callable[[], None]:
    """Pick faster PyTorch settings for a model on the CPU and return a function that puts the old ones back.

    Args:
        device: Device of the model. Nothing changes unless it is the CPU.
        model_path: Path of the weights. ONNX Runtime has threads of its own, so PyTorch keeps only two for the steps
            around an ONNX model.
    """
    torch = sys.modules.get("torch")
    if torch is None or str(device) != "cpu":
        return lambda: None

    threads, onednn = torch.get_num_threads(), torch.backends.mkldnn.enabled
    limits = [threads, fast_core_count() or threads]
    if str(model_path).endswith(".onnx"):
        limits.append(2)
    elif onednn and onednn_is_slow():
        limits.append(THREADS_WITHOUT_ONEDNN)
        torch.backends.mkldnn.enabled = False
    chosen = min(limits)
    torch.set_num_threads(chosen)

    def restore() -> None:
        torch.backends.mkldnn.enabled = onednn
        # Ultralytics picks its own number of threads on the first prediction, keep that one
        if torch.get_num_threads() == chosen:
            torch.set_num_threads(threads)

    return restore
