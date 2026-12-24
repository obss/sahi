"""Torch-related utilities for tensor operations."""

import re
from typing import TYPE_CHECKING

import numpy as np
from PIL.Image import Image

from sahi.logger import logger
from sahi.utils.import_utils import is_available

if TYPE_CHECKING:
    import torch


def empty_cuda_cache() -> None:
    """Release all unused cached memory from the CUDA allocator.

    Acts as a no-op when torch is not installed, so it is safe to call
    unconditionally regardless of the runtime environment.
    """
    if not is_available("torch"):
        return
    import torch

    torch.cuda.empty_cache()


def to_float_tensor(img: np.ndarray | Image) -> "torch.Tensor":
    """Convert PIL.Image or numpy array to torch.FloatTensor.

    Converts a PIL.Image (RGB) or numpy.ndarray (H x W x C) in the range [0, 255]
    to a torch.FloatTensor of shape (C x H x W).

    Args:
        img: PIL.Image or numpy array
    Returns:
        torch.tensor
    """
    import torch

    nparray: np.ndarray
    if isinstance(img, np.ndarray):
        nparray = img
    else:
        nparray = np.array(img)
    nparray = nparray.transpose((2, 0, 1))
    tensor = torch.from_numpy(np.array(nparray)).float()
    if tensor.max() > 1:
        tensor /= 255
    return tensor


def torch_to_numpy(img: "torch.Tensor") -> np.ndarray:
    """Convert a torch image tensor to a numpy array in HWC format.

    Pixel values greater than 1 are rescaled to [0, 1] by dividing by 255.

    Args:
        img: A torch.Tensor of shape (C, H, W).

    Returns:
        A numpy array of shape (H, W, C) with values in [0, 1].
    """
    arr = img.cpu().numpy()
    if arr.max() > 1:
        arr = arr / 255
    return arr.transpose((1, 2, 0))


def select_device(device: "str | torch.device | None" = None) -> "str | torch.device":
    """Pick the torch device to run on.

    Args:
        device: ``"cuda"``, ``"cuda:N"`` or ``"N"`` for a CUDA GPU, counted among the visible ones as in
            PyTorch, ``"mps"`` for Apple Metal or ``"cpu"``. ``None`` picks the best one: cuda:0, then mps,
            then cpu. A device that is not there falls back to the CPU with a warning.

    Returns:
        A ``torch.device``, or the string ``"cpu"`` when torch is not installed.
    """
    name = "" if device is None else str(device).strip().lower()
    if name == "none":
        name = ""
    if not is_available("torch"):
        if name not in ("", "cpu"):
            raise ImportError(f"torch is required to use device='{device}'. Install it with: pip install torch")
        return "cpu"

    import torch

    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if not name:
        name = "cuda" if cuda else "mps" if mps else "cpu"
    if name.isdigit():
        name = f"cuda:{name}"
    elif name == "cuda":
        name = "cuda:0"

    gpu = re.fullmatch(r"cuda:(\d+)", name)
    if name == "cpu" or (name == "mps" and mps) or (cuda and gpu and int(gpu[1]) < torch.cuda.device_count()):
        return torch.device(name)
    logger.warning(f"device {device!r} is not available, using cpu")
    return torch.device("cpu")
