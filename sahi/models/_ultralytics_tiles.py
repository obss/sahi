"""Ultralytics input and predictor for pre-uploaded tiles."""

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import numpy as np
import torch
from ultralytics.data.loaders import LoadPilAndNumpy, SourceTypes
from ultralytics.engine.predictor import BasePredictor


def tile_batch(tiles: list[torch.Tensor], dtype: torch.dtype, channels_last: bool) -> torch.Tensor:
    """Stack HWC uint8 device tiles into the normalized BCHW batch the network runs on."""
    # A stacked HWC batch permuted to BCHW already has channels last strides: an FP16 PyTorch
    # network takes it as is, others get the dense layout.
    layout = torch.channels_last if channels_last and dtype == torch.float16 else torch.contiguous_format
    return torch.stack(tiles).permute(0, 3, 1, 2).to(dtype=dtype, memory_format=layout).div_(255)


class TileSource(LoadPilAndNumpy):
    """Pair CUDA RGB views for inference with the original BGR pixels used by Results."""

    source_type = SourceTypes(tensor=True)

    def __init__(
        self,
        images: list[np.ndarray],
        tiles: list[torch.Tensor],
        dtype: torch.dtype = torch.float32,
        channels_last: bool = True,
    ) -> None:
        """Initialize one image batch with matching host and device tiles in the dtype the network runs in."""
        super().__init__(images)
        self.pixels = tile_batch(tiles, dtype, channels_last)

    def __iter__(self) -> Iterator[tuple[list[str], torch.Tensor, list[str]]]:
        """Yield the normalized tensor for this batch while retaining the host images."""
        yield self.paths, self.pixels, [""] * self.bs


@lru_cache(maxsize=3)
def tile_predictor(predictor_type: Any) -> type[BasePredictor]:
    """Extend a native task predictor with pre-uploaded input, retaining its task-specific result handling."""

    class TilePredictor(predictor_type):
        def postprocess(self, preds: Any, img: torch.Tensor, orig_imgs: Any, **kwargs: Any) -> list:
            """Use the matching original pixels when building task results for a paired batch."""
            if isinstance(self.dataset, TileSource) and orig_imgs is self.dataset.pixels:
                orig_imgs = self.dataset.im0
            return super().postprocess(preds, img, orig_imgs, **kwargs)

    return TilePredictor


def cpu_core_count() -> int:
    """Physical cores this process may use."""
    import psutil

    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    try:
        from ultralytics.utils import cpu_threads  # also knows container limits
    except ImportError:
        return min(cores, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else cores
    return cpu_threads(cores)


class OnnxWorkers:
    """Run the images of a batch at the same time on the CPU, each on one core."""

    def __init__(self, network: Any, workers: int, weights: str) -> None:
        """Load the weights into a session that uses one thread per image."""
        import onnxruntime

        self.network = network
        self.count = workers
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._pool = ThreadPoolExecutor(workers, "sahi-onnx")

    def _run(self, image: np.ndarray) -> list[np.ndarray]:
        """Run one BCHW image."""
        return self._session.run(None, {self._input: image})

    def __call__(self, batch: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """Run a BCHW batch and return its outputs the way the Ultralytics network does."""
        images = batch.numpy()
        results = list(self._pool.map(self._run, [images[i : i + 1] for i in range(len(images))]))
        outputs = [torch.from_numpy(np.concatenate(output)) for output in zip(*results)]
        return outputs[0] if len(outputs) == 1 else outputs

    def close(self) -> None:
        """Stop the threads."""
        self._pool.shutdown(wait=False)
