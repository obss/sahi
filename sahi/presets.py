"""Ready-made settings for sliced prediction, one set per goal."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sahi.utils.file import load_yaml

# arguments of AutoDetectionModel.from_pretrained, tuned for Ultralytics models trained at 640
MODEL_SETTINGS = {"image_size": int, "half": bool}
# arguments of get_sliced_prediction
PREDICT_SETTINGS = {
    "slice_height": int,
    "slice_width": int,
    "batch_size": int,
    "perform_standard_pred": bool,
    "standard_pred_image_size": int,
}

_TILES = {"image_size": 640, "half": True, "slice_height": 640, "slice_width": 640, "batch_size": 8}

PRESETS: dict[str, dict[str, Any]] = {
    # tiles and full image, like the defaults but faster
    "balanced": _TILES,
    # skips the full image
    "fast": {**_TILES, "perform_standard_pred": False},
    # does not slice images up to 1920 pixels, for few false detections
    "precise": {**_TILES, "image_size": 1920, "slice_height": 1920, "slice_width": 1920},
    # also runs the full image at 1920, finds the most objects
    "thorough": {**_TILES, "standard_pred_image_size": 1920},
}


@dataclass(frozen=True)
class Preset:
    """Settings of a preset, `model` for from_pretrained and `predict` for get_sliced_prediction."""

    model: dict[str, Any]
    predict: dict[str, Any]


def load_preset(preset: str) -> Preset:
    """Return the settings of a built-in preset or of a YAML file."""
    if preset.lower() in PRESETS:
        settings = dict(PRESETS[preset.lower()])
    elif Path(preset).suffix.lower() in (".yaml", ".yml"):
        settings = load_yaml(preset)
        if not settings:
            raise ValueError(f"{preset} has no settings")
    else:
        raise ValueError(f"no preset {preset!r}, use one of {list(PRESETS)} or a YAML file")

    known = {**MODEL_SETTINGS, **PREDICT_SETTINGS}
    for name, value in settings.items():
        if name not in known:
            raise ValueError(f"unknown setting {name!r} in {preset}, use one of {sorted(known)}")
        kind = known[name]
        if type(value) is not kind or (kind is int and value < 1):
            expected = "true or false" if kind is bool else "a whole number of at least 1"
            raise ValueError(f"{name} in {preset} must be {expected}, got {value!r}")
    return Preset(
        model={name: value for name, value in settings.items() if name in MODEL_SETTINGS},
        predict={name: value for name, value in settings.items() if name in PREDICT_SETTINGS},
    )
