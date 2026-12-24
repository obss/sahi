"""Predefined settings for sliced prediction, one set per goal."""

from pathlib import Path
from typing import Any

from sahi.utils.file import load_yaml

_TILES = {"image_size": 640, "half": True, "slice_height": 640, "slice_width": 640, "batch_size": 8}

PRESETS: dict[str, dict[str, Any]] = {
    # tiles and full image, like the defaults but faster
    "balanced": _TILES,
    # skips the full image
    "fast": {**_TILES, "perform_standard_pred": False},
    # does not slice images up to 1920 pixels, for few false detections
    "precise": {"image_size": 1920, "half": True, "slice_height": 1920, "slice_width": 1920},
    # also runs the full image at 1920, finds the most objects
    "thorough": {**_TILES, "standard_pred_image_size": 1920},
}


def first_given(*values: Any) -> Any:
    """Return the first value that is not None."""
    return next((value for value in values if value is not None), None)


def load_preset(preset: str) -> dict[str, Any]:
    """Return the settings of a built-in preset or of a YAML file."""
    if preset in PRESETS:
        return dict(PRESETS[preset])
    if Path(preset).suffix not in (".yaml", ".yml"):
        raise ValueError(f"no preset {preset!r}, use one of {list(PRESETS)} or a YAML file")
    settings = load_yaml(preset)
    known = {name for values in PRESETS.values() for name in values}
    if unknown := set(settings) - known:
        raise ValueError(f"unknown settings {sorted(unknown)} in {preset}, use {sorted(known)}")
    return settings
