"""TorchVision detection model wrapper for SAHI.

Provides integration with PyTorch's TorchVision library for object detection
and instance segmentation models.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from sahi.constants import COCO_CLASSES
from sahi.logger import logger
from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list
from sahi.utils.cv import get_coco_segmentation_from_bool_mask
from sahi.utils.torchvision import MODEL_NAME_TO_CONSTRUCTOR

if TYPE_CHECKING:
    import torch


class TorchVisionDetectionModel(DetectionModel):
    """TorchVision object detection model.

    Supports various TorchVision detection models like Faster R-CNN, Mask R-CNN, etc.
    """

    requires_contiguous_input = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize TorchVision detection model."""
        existing_packages = getattr(self, "required_packages", None) or []
        self.required_packages = [*list(existing_packages), "torch", "torchvision"]
        super().__init__(*args, **kwargs)

    def load_model(self) -> None:
        """Load TorchVision model from config and weights."""
        import torch

        # read config params
        model_name = None
        num_classes = None
        if self.config_path is not None:
            with open(self.config_path) as stream:
                try:
                    config = yaml.safe_load(stream)
                except yaml.YAMLError as exc:
                    raise RuntimeError(exc)

            model_name = config.get("model_name", None)
            num_classes = config.get("num_classes", None)

        # complete params if not provided in config
        if not model_name:
            model_name = "fasterrcnn_resnet50_fpn"
            logger.warning(f"model_name not provided in config, using default model_type: {model_name}'")
        if num_classes is None:
            logger.warning("num_classes not provided in config, using default num_classes: 91")
            num_classes = 91
        if self.model_path is None:
            logger.warning("model_path not provided in config, using pretrained weights and default num_classes: 91.")
            weights = "DEFAULT"
            num_classes = 91
        else:
            weights = None

        # load model
        # Note: torchvision >= 0.13 is required for the 'weights' parameter
        model = MODEL_NAME_TO_CONSTRUCTOR[model_name](num_classes=num_classes, weights=weights)
        if self.model_path:
            try:
                model.load_state_dict(torch.load(self.model_path))
            except Exception as e:
                logger.error(f"Invalid {self.model_path=}")
                raise TypeError("model_path is not a valid torchvision model path: ", e)

        self.set_model(model)

    def set_model(self, model: Any, **kwargs: Any) -> None:
        """Sets the underlying TorchVision model.

        Args:
            model: Any
                A TorchVision model
            **kwargs: Any
                Additional keyword arguments for model setup.
        """
        model.eval()
        self.model = model.to(self.device)

        # set category_mapping

        if self.category_mapping is None:
            category_names = {str(i): COCO_CLASSES[i] for i in range(len(COCO_CLASSES))}
            self.category_mapping = category_names

    def perform_inference(self, image: np.ndarray, image_size: int | None = None) -> None:
        """Prediction is performed using self.model and the prediction result is set to self._original_predictions.

        Args:
            image: np.ndarray
                A numpy array that contains the image to be predicted. 3 channel image should be in RGB order.
            image_size: int
                Inference input size.
        """
        import torch

        self._predict_tensor_batch(
            torch.from_numpy(np.require(image, requirements=["C", "W"])).unsqueeze(0).to(self.device)
        )

    def perform_batch_inference(self, images: list[np.ndarray]) -> None:
        """Run equally sized tiles together, preserving per-image resizing and padding for mixed shapes."""
        import torch

        if (
            type(self).perform_inference is not TorchVisionDetectionModel.perform_inference
            or not images
            or any(image.shape != images[0].shape for image in images)
        ):
            super().perform_batch_inference(images)
            return
        self._predict_tensor_batch(torch.from_numpy(np.stack(images)).to(self.device))

    def _image_size_attributes(self, image_size: int) -> list[tuple[Any, dict[str, Any]]]:
        """Every prediction copies ``image_size`` to the transform, so that needs its own values back too."""
        transform = self.model.transform
        # the transform keeps its current values, listed only so they are put back afterwards
        return [
            *super()._image_size_attributes(image_size),
            (transform, {"min_size": transform.min_size, "max_size": transform.max_size}),
        ]

    def _predict_tensor_batch(self, batch: "torch.Tensor") -> None:
        """Normalize the tile intensities independently and run one forward pass."""
        import torch

        self._original_shapes = [tuple(batch.shape[1:])] * len(batch)
        self._batch_images = None
        assert self.model is not None
        if self.image_size is not None:
            height, width = batch.shape[1:3]
            self.model.transform.min_size = (self.image_size * min(height, width) / max(height, width),)
            self.model.transform.max_size = self.image_size

        with torch.no_grad():
            batch = batch.permute(0, 3, 1, 2).float()
            scale = torch.where(batch.amax(dim=(1, 2, 3), keepdim=True) > 1, 255.0, 1.0)
            self._original_predictions = self.model(list((batch / scale).unbind()))

    def _tensor_slice_predictor(self, tile_shape: tuple[int, ...]) -> Callable | None:
        """Run a batch of same-sized RGB views without copying each tile from the host."""
        import torch

        if type(self) is TorchVisionDetectionModel:
            return lambda tiles, _: self._predict_tensor_batch(torch.stack(tiles))
        return None

    @property
    def num_categories(self) -> int:
        """Returns number of categories."""
        assert self.category_mapping is not None
        return len(self.category_mapping)

    @property
    def has_mask(self) -> bool:
        """Returns if model output contains segmentation mask."""
        return hasattr(self.model, "roi_heads") and hasattr(self.model.roi_heads, "mask_predictor")

    @property
    def category_names(self) -> list:
        """Return category names from mapping."""
        assert self.category_mapping is not None
        return list(self.category_mapping.values())

    def _create_object_prediction_list_from_original_predictions(
        self,
        shift_amount_list: list[list[int | float]] | None = [[0, 0]],
        full_shape_list: list[list[int | float]] | None = None,
    ) -> None:
        """Convert predictions to ObjectPrediction list.

        self._original_predictions is converted to a list of prediction.ObjectPrediction and set to
        self._object_prediction_list_per_image.

        Args:
            shift_amount_list: list of list
                To shift the box and mask predictions from sliced image to full sized image, should
                be in the form of List[[shift_x, shift_y],[shift_x, shift_y],...]
            full_shape_list: list of list
                Size of the full image after shifting, should be in the form of
                List[[height, width],[height, width],...]
        """
        original_predictions = self._original_predictions

        # compatilibty for sahi v0.8.15
        shift_amount_list = fix_shift_amount_list(shift_amount_list)
        full_shape_list = fix_full_shape_list(full_shape_list)

        object_prediction_list_per_image = []
        for image_ind, image_predictions in enumerate(original_predictions):
            # get indices of boxes with score > confidence_threshold
            scores = image_predictions["scores"].cpu().detach().numpy()
            selected_indices = np.where(scores > self.confidence_threshold)[0]

            # parse boxes, masks, scores, category_ids from predictions
            category_ids = list(image_predictions["labels"][selected_indices].cpu().detach().numpy())
            boxes = list(image_predictions["boxes"][selected_indices].cpu().detach().numpy())
            scores = scores[selected_indices]

            # check if predictions contain mask
            masks = image_predictions.get("masks", None)
            if masks is not None:
                masks = list(
                    (image_predictions["masks"][selected_indices] > self.mask_threshold).cpu().detach().numpy()
                )
            else:
                masks = None

            # create object_prediction_list
            object_prediction_list = []

            shift_amount = shift_amount_list[image_ind] if shift_amount_list else [0, 0]
            full_shape = None if full_shape_list is None else full_shape_list[image_ind]

            for ind in range(len(boxes)):
                if masks is not None:
                    segmentation = get_coco_segmentation_from_bool_mask(masks[ind])
                else:
                    segmentation = None

                object_prediction = ObjectPrediction(
                    bbox=boxes[ind],
                    segmentation=segmentation,
                    category_id=int(category_ids[ind]),
                    category_name=self.category_mapping[str(int(category_ids[ind]))] if self.category_mapping else "",
                    shift_amount=shift_amount,
                    score=scores[ind],
                    full_shape=full_shape,
                )
                object_prediction_list.append(object_prediction)
            object_prediction_list_per_image.append(object_prediction_list)

        self._object_prediction_list_per_image = object_prediction_list_per_image
