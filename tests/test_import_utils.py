"""Tests for the package checks in sahi.utils.import_utils and the sahi logger."""

import inspect
import logging
import re
from collections.abc import Callable

import pytest

from sahi.logger import PKG_INFO_LEVEL, SahiLoggerFormatter
from sahi.utils import import_utils
from sahi.utils.import_utils import (
    check_requirements,
    ensure_package_minimum_version,
    get_opencv_conflict_message,
    get_package_info,
    is_available,
    print_environment_info,
)

MISSING_PACKAGE = "this_package_definitely_does_not_exist_12345"


@pytest.mark.parametrize("func", [check_requirements, ensure_package_minimum_version])
def test_helpers_are_not_generators(func: Callable) -> None:
    """A trailing yield would silently disable these checks; guard against it."""
    assert not inspect.isgeneratorfunction(func)


def test_package_info(caplog: pytest.LogCaptureFixture) -> None:
    assert is_available("numpy") is True
    assert is_available(MISSING_PACKAGE) is False
    assert get_package_info(MISSING_PACKAGE, verbose=False) == (False, "N/A")
    available, version = get_package_info("numpy", verbose=False)
    assert available is True
    assert version not in ("N/A", "")
    # cv2 has no distribution of that name, so its version comes from the module
    assert get_package_info("cv2", verbose=False) == (True, __import__("cv2").__version__)
    with caplog.at_level(PKG_INFO_LEVEL, logger="sahi"):
        get_package_info("numpy")
    assert f"numpy version {version} is available." in caplog.text


def test_print_environment_info(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(PKG_INFO_LEVEL, logger="sahi"):
        print_environment_info()
    assert "torch version" in caplog.text
    assert "opencv-python" in caplog.text


@pytest.mark.parametrize(
    ("packages", "missing"),
    [
        pytest.param([], None, id="none"),
        pytest.param(["numpy"], None, id="installed"),
        # only the missing package is named
        pytest.param(["numpy", MISSING_PACKAGE], [MISSING_PACKAGE], id="missing"),
    ],
)
def test_check_requirements(packages: list[str], missing: list[str] | None) -> None:
    if missing is None:
        assert check_requirements(packages) is None
    else:
        with pytest.raises(ImportError) as exc_info:
            check_requirements(packages)
        assert str(exc_info.value).endswith(str(missing))


@pytest.mark.parametrize(
    ("available", "version", "min_version", "satisfied"),
    [
        pytest.param(True, "2.0.0", "1.0.0", True, id="satisfied"),
        pytest.param(True, "1.0.0", "2.0.0", False, id="too-low"),
        pytest.param(False, "N/A", "2.0.0", True, id="absent"),
        pytest.param(True, "unknown", "2.0.0", True, id="unknown"),
    ],
)
def test_ensure_package_minimum_version(
    monkeypatch: pytest.MonkeyPatch, available: bool, version: str, min_version: str, satisfied: bool
) -> None:
    monkeypatch.setattr(import_utils, "get_package_info", lambda name, verbose=False: (available, version))
    if satisfied:
        assert ensure_package_minimum_version("somepkg", min_version) is None
    else:
        with pytest.raises(ImportError, match="somepkg"):
            ensure_package_minimum_version("somepkg", min_version)


@pytest.mark.parametrize(
    ("versions", "expected"),
    [
        pytest.param({"opencv-python": "5.0.0.93"}, None, id="single"),
        pytest.param({"opencv-python": "5.0.0.93", "opencv-python-headless": "5.0.0.93"}, None, id="agree"),
        pytest.param(
            {"opencv-python": "5.0.0.93", "opencv-python-headless": "4.10.0.84"},
            "opencv-python==5.0.0.93 opencv-python-headless==5.0.0.93",
            id="newest",
        ),
        # 4.9 must not win over 4.10 through string comparison
        pytest.param(
            {"opencv-python": "4.9.0.80", "opencv-python-headless": "4.10.0.84"},
            "opencv-python==4.10.0.84 opencv-python-headless==4.10.0.84",
            id="numeric",
        ),
    ],
)
def test_opencv_conflict_message(monkeypatch: pytest.MonkeyPatch, versions: dict, expected: str | None) -> None:
    monkeypatch.setattr(import_utils, "get_opencv_distribution_versions", lambda: versions)
    message = get_opencv_conflict_message()
    if expected is None:
        assert message is None
    else:
        assert message is not None
        assert f"`pip install --force-reinstall {expected}`" in message


@pytest.mark.parametrize(
    ("level", "message", "text", "colored"),
    [
        # package lines are short and color the name and version
        pytest.param(
            PKG_INFO_LEVEL, "torch version 2.0 is available.", "torch version 2.0 is available.", True, id="pkg"
        ),
        pytest.param(PKG_INFO_LEVEL, "plain message", "plain message", False, id="pkg-fallback"),
        pytest.param(logging.WARNING, "careful", "- sahi - WARNING - careful (", True, id="warning"),
    ],
)
def test_logger_formatter(level: int, message: str, text: str, colored: bool) -> None:
    record = logging.LogRecord("sahi", level, __file__, 1, message, None, None)
    formatted = SahiLoggerFormatter().format(record)
    assert text in re.sub(r"\x1b\[[0-9;]*m", "", formatted)
    assert ("\x1b[" in formatted) == colored
