"""Tests for PyTorch utility functions."""

import warnings

import numpy as np
import pytest
import torch
from PIL import Image

from sahi.utils import torch_utils
from sahi.utils.torch_utils import empty_cuda_cache, select_device, to_float_tensor, torch_to_numpy

MPS_AVAILABLE = torch.backends.mps.is_available()


def test_tensor_conversions() -> None:
    """Arrays and images become CHW floats in [0, 1] and back to HWC arrays."""
    array = np.random.default_rng(0).integers(0, 256, (10, 12, 3), dtype=np.uint8)
    for image in (array, Image.fromarray(array)):
        tensor = to_float_tensor(image)
        assert tensor.shape == (3, 10, 12)
        assert float(tensor.max()) <= 1
        np.testing.assert_allclose(torch_to_numpy(tensor), array / 255, atol=1e-6)
    # values above 1 are scaled down
    np.testing.assert_allclose(torch_to_numpy(torch.full((3, 2, 2), 255.0)), np.ones((2, 2, 3)))


def test_empty_cuda_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cache is emptied when torch is installed, and nothing happens without it."""
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    empty_cuda_cache()
    assert calls == [1]
    monkeypatch.setattr(torch_utils, "is_available", lambda name: False)
    empty_cuda_cache()
    assert calls == [1]


@pytest.mark.parametrize(
    ("device", "cuda", "mps", "expected"),
    [
        pytest.param(None, True, True, "cuda:0", id="auto-prefers-cuda"),
        pytest.param(None, False, True, "mps", id="auto-mps"),
        pytest.param("None", False, False, "cpu", id="auto-cpu"),
        # an explicit request is never overridden by auto-detection
        pytest.param("cpu", True, True, "cpu", id="explicit-cpu"),
        pytest.param(" CUDA ", True, False, "cuda:0", id="cuda"),
        pytest.param("0", True, False, "cuda:0", id="index"),
        pytest.param(torch.device("cuda", 0), True, False, "cuda:0", id="torch-device"),
        # a device that is not there falls back to the CPU instead of raising
        pytest.param("cuda:1", True, False, "cpu", id="missing-gpu"),
        pytest.param("cuda", False, False, "cpu", id="no-cuda"),
        pytest.param("mps", False, False, "cpu", id="no-mps"),
        pytest.param("tpu", False, False, "cpu", id="unknown"),
    ],
)
def test_select_device(
    monkeypatch: pytest.MonkeyPatch, device: str | None, cuda: bool, mps: bool, expected: str
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: int(cuda))
    # torch.has_mps warns on every access and is gone in newer torch
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selected = select_device(device)
    assert not [w for w in caught if "has_mps" in str(w.message)]
    assert isinstance(selected, torch.device)
    assert str(selected) == expected


@pytest.mark.parametrize(("device", "expected"), [(None, "cpu"), ("cpu", "cpu"), ("cuda", ImportError)])
def test_select_device_without_torch(monkeypatch: pytest.MonkeyPatch, device: str | None, expected: object) -> None:
    monkeypatch.setattr(torch_utils, "is_available", lambda name: False)
    if expected is ImportError:
        with pytest.raises(ImportError, match="torch is required"):
            select_device(device)
    else:
        assert select_device(device) == expected


@pytest.mark.skipif(not MPS_AVAILABLE, reason="requires an Apple Silicon machine with MPS")
def test_mps() -> None:
    """On a Mac without CUDA auto-detection lands on MPS, and tensors run there."""
    assert str(select_device()) == "mps"
    device = select_device("mps")
    tensor = torch.ones(4, 4, device=device)
    assert tensor.device.type == "mps"
    assert torch.equal((tensor * 2).cpu(), torch.full((4, 4), 2.0))
