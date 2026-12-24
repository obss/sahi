"""SAM 3 model wrapper for SAHI, using text prompts through Ultralytics."""

from typing import Any

import numpy as np

from sahi.models.ultralytics import UltralyticsDetectionModel
from sahi.utils.cv import rgb_to_bgr


class SAM3DetectionModel(UltralyticsDetectionModel):
    """Segment every object that matches a text prompt with SAM 3.

    The names in ``category_mapping`` are the text prompts, e.g. ``{"0": "car", "1": "person"}``.
    Slices are predicted one at a time, the Ultralytics predictor takes a single image.
    """

    def load_model(self) -> None:
        """Create the SAM 3 predictor. The weights are read on the first prediction."""
        from ultralytics.models.sam import SAM3SemanticPredictor

        overrides = {
            "model": self.model_path or "sam3.pt",
            "task": "segment",
            "mode": "predict",
            "imgsz": self.image_size or 1008,
            "device": self.device,
            "save": False,
            "verbose": False,
            **self._speed_overrides(),
        }
        self.set_model(SAM3SemanticPredictor(overrides=overrides))

    def set_model(self, model: Any, **kwargs: Any) -> None:
        """Set the SAM 3 predictor and number the text prompts from 0, as SAM 3 does.

        Args:
            model: Any
                An Ultralytics ``SAM3SemanticPredictor``
            **kwargs: Any
                Additional keyword arguments for model setup.
        """
        if not self.category_mapping:
            raise ValueError('SAM 3 needs text prompts, pass them as category_mapping={"0": "car", "1": "person"}')
        self.category_mapping = {str(ind): name for ind, name in enumerate(self.category_mapping.values())}
        self.model = model
        # the predictor's own size, used when image_size is None
        self._default_imgsz = getattr(getattr(model, "args", None), "imgsz", None)

    @property
    def has_mask(self) -> bool:
        """SAM 3 always returns masks."""
        return True

    @property
    def is_obb(self) -> bool:
        """SAM 3 has no oriented boxes."""
        return False

    def perform_batch_inference(self, images: list[np.ndarray]) -> None:
        """Predict the images one by one with the category names as text prompts.

        Args:
            images: list[np.ndarray]
                List of numpy arrays (H, W, C) in RGB order.
        """
        if self.model is None or not self.category_mapping:
            raise ValueError("Model is not loaded, load it by calling .load_model()")
        self.model.args.conf = self.confidence_threshold
        prompts = list(self.category_mapping.values())
        imgsz = self.image_size or self._default_imgsz
        if imgsz:
            self.model.args.imgsz = imgsz
        results = [self.model(rgb_to_bgr(image), text=prompts)[0] for image in images]
        self._original_predictions = self._extract_predictions(results)
        self._original_shapes = [image.shape for image in images]
