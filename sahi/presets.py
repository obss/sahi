"""Ready-made settings for sliced prediction, one set per goal."""

from pathlib import Path
from typing import Any

from sahi.utils.file import load_yaml

_TILES = {"image_size": 640, "half": True, "slice_height": 640, "slice_width": 640, "batch_size": 8}

PRESETS: dict[str, dict[str, Any]] = {
    # the defaults, the same as not giving a preset
    "none": {},
    # tiles and full image, like the defaults but faster
    "balanced": _TILES,
    # skips the full image
    "fast": {**_TILES, "perform_standard_pred": False},
    # does not slice images up to 1920 pixels, for few false detections
    "precise": {**_TILES, "image_size": 1920, "slice_height": 1920, "slice_width": 1920},
}

SETTING_TYPES = {
    "image_size": int,
    "half": bool,
    "slice_height": int,
    "slice_width": int,
    "batch_size": int,
    "perform_standard_pred": bool,
    "standard_pred_image_size": int,
}


def load_preset(preset: str) -> dict[str, Any]:
    """Return the settings of a built-in preset or of a YAML file."""
    if preset.lower() in PRESETS:
        return dict(PRESETS[preset.lower()])
    if Path(preset).suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"no preset {preset!r}, use one of {list(PRESETS)} or a YAML file")

    settings = load_yaml(preset)
    for name, value in settings.items():
        if name not in SETTING_TYPES:
            raise ValueError(f"unknown setting {name!r} in {preset}, use one of {list(SETTING_TYPES)}")
        kind = SETTING_TYPES[name]
        if type(value) is not kind or (kind is int and value < 1):
            expected = "true or false" if kind is bool else "a whole number of at least 1"
            raise ValueError(f"{name} in {preset} must be {expected}, got {value!r}")
    return settings
