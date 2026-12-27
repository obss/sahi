"""Tests for the CPU settings used during a prediction."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from sahi.utils import cpu

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def torch_settings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start with 4 threads and oneDNN on, on a CPU without slower cores, and put the settings back."""
    threads, onednn = torch.get_num_threads(), torch.backends.mkldnn.enabled
    monkeypatch.setattr(cpu, "fast_core_count", lambda: None)
    monkeypatch.setattr(cpu, "onednn_is_slow", lambda: False)
    torch.set_num_threads(4)
    torch.backends.mkldnn.enabled = True
    yield
    torch.set_num_threads(threads)
    torch.backends.mkldnn.enabled = onednn


@pytest.mark.parametrize(
    ("device", "model_path", "fast_cores", "expected"),
    [
        pytest.param("cpu", "model.pt", None, 4, id="same-cores"),
        pytest.param("cpu", "model.pt", 3, 3, id="fast-cores"),
        pytest.param("cpu", None, 8, 4, id="never-more-threads"),
        pytest.param("cpu", "model.onnx", None, 2, id="onnx"),
        pytest.param("cuda:0", "model.onnx", 3, 4, id="gpu"),
    ],
)
def test_threads(
    monkeypatch: pytest.MonkeyPatch, device: str, model_path: str | None, fast_cores: int | None, expected: int
) -> None:
    """The thread count fits the model and the CPU during a prediction and goes back afterwards."""
    monkeypatch.setattr(cpu, "fast_core_count", lambda: fast_cores)
    restore = cpu.speed_up_cpu(device, model_path)
    assert torch.get_num_threads() == expected
    restore()
    assert torch.get_num_threads() == 4


def test_slow_onednn_is_off_during_a_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    """A slow oneDNN is turned off only until the settings are put back."""
    monkeypatch.setattr(cpu, "onednn_is_slow", lambda: True)
    torch.set_num_threads(10)
    restore = cpu.speed_up_cpu("cpu", "model.pt")
    assert not torch.backends.mkldnn.enabled
    assert torch.get_num_threads() == 8
    restore()
    assert torch.backends.mkldnn.enabled
    assert torch.get_num_threads() == 10


def test_threads_picked_during_a_prediction_stay() -> None:
    """A thread count the framework sets itself is not overwritten."""
    restore = cpu.speed_up_cpu("cpu", "model.onnx")
    torch.set_num_threads(3)
    restore()
    assert torch.get_num_threads() == 3


def test_all_cores_are_the_same_without_the_linux_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """CPUs with one kind of core have no list of fast cores."""
    monkeypatch.undo()
    monkeypatch.setattr(cpu, "FAST_CORES", tmp_path / "cpus")
    assert cpu.fast_core_count() is None
