"""Ultralytics input and predictor for pre-uploaded tiles."""

from collections.abc import Iterator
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
