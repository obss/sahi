"""Ultralytics detection model wrapper for SAHI.

Provides integration with Ultralytics YOLO models for object detection,
instance segmentation, and oriented bounding box detection.
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from sahi.logger import logger
from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list
from sahi.utils.cv import get_coco_segmentation_from_bool_mask, rgb_to_bgr

if TYPE_CHECKING:
    from sahi.slicing import SlicedImage


class UltralyticsDetectionModel(DetectionModel):
    """Detection model for Ultralytics YOLO models.

    Supports PyTorch (.pt), ONNX (.onnx), OpenVINO (.xml or _openvino_model/),
    NCNN (.param or _ncnn_model/), and TorchScript (.torchscript) models.
    """

    requires_contiguous_input: bool = False

    def __init__(self, *args: Any, fuse: bool = False, task: str | None = None, **kwargs: Any) -> None:
        """Initialize the Ultralytics detection model.

        Accepts all arguments from ``DetectionModel.__init__`` plus the
        following keyword arguments.

        Args:
            *args: Variable length argument list passed to DetectionModel.
            fuse: If True, fuse Conv2d and BatchNorm2d layers for faster
                inference. Default: False.
            task: Ultralytics task type (e.g. ``"detect"``, ``"segment"``,
                ``"obb"``). When None, the task is inferred from the model.
                Default: None.
            **kwargs: Arbitrary keyword arguments passed to DetectionModel.
        """
        self.fuse: bool = fuse
        self.task: str | None = task
        existing_packages = getattr(self, "required_packages", None) or []
        self.required_packages = [*list(existing_packages), "ultralytics"]
        super().__init__(*args, **kwargs)

    def load_model(self) -> None:
        """Detection model is initialized and set to self.model."""
        from ultralytics import YOLO

        try:
            assert self.model_path is not None, "model_path must be provided for Ultralytics models"
            if self.task:
                model = YOLO(self.model_path, task=self.task)
            else:
                model = YOLO(self.model_path)

            # Only call .to(device) for PyTorch models, not ONNX,OpenVINO,Ncnn.
            if self.model_path and isinstance(self.model_path, str) and self.model_path.endswith(".pt"):
                model.to(self.device)
            self.set_model(model)
            if self.fuse and hasattr(model, "fuse"):
                model.fuse()

        except Exception as e:
            raise TypeError("model_path is not a valid Ultralytics model path: ", e)

    def set_model(self, model: Any, **kwargs: Any) -> None:
        """Sets the underlying Ultralytics model.

        Args:
            model: Any
                A Ultralytics model
            **kwargs: Any
                Additional keyword arguments for model setup.
        """
        self.model = model
        # Build category_mapping from the model's class names unless one was passed in
        if not self.category_mapping:
            self._category_mapping_from_model = True
        if getattr(self, "_category_mapping_from_model", False):
            self.category_mapping = self._category_mapping_from_model_names()

    def _category_mapping_from_model_names(self) -> dict[str, str]:
        """Map each class index to the class name the model currently reports."""
        return {str(ind): category_name for ind, category_name in enumerate(self.category_names)}

    def perform_inference(self, image: np.ndarray) -> None:
        """Prediction is performed using self.model and the prediction result is set to self._original_predictions.

        Args:
            image: np.ndarray
                A numpy array that contains the image to be predicted. 3 channel image should be in RGB order.
        """
        self.perform_batch_inference([image])

    def _extract_predictions(self, prediction_result: Any) -> list:
        """Extracts predictions from YOLO result objects into the internal format.

        Args:
            prediction_result: list of YOLO Result objects from self.model()

        Returns:
            list of extracted predictions (tensors or tuple of tensors per image)
        """
        import torch

        if self.has_mask:
            device = getattr(self.model, "device", "cpu")
            return [
                (result.boxes.data, result.masks.data if result.masks else torch.empty(0, device=device))
                for result in prediction_result
            ]
        elif self.is_obb:
            device = getattr(self.model, "device", "cpu")
            return [
                (
                    torch.cat(
                        [
                            result.obb.xyxy,
                            result.obb.conf.unsqueeze(-1),
                            result.obb.cls.unsqueeze(-1),
                        ],
                        dim=1,
                    )
                    if result.obb is not None
                    else torch.empty((0, 6), device=device),
                    result.obb.xyxyxyxy if result.obb is not None else torch.empty((0, 4, 2), device=device),
                )
                for result in prediction_result
            ]
        else:
            return [result.boxes.data for result in prediction_result]

    def perform_batch_inference(self, images: list[np.ndarray]) -> None:
        """Performs inference on a batch of images using native YOLO batch support.

        Args:
            images: list[np.ndarray]
                List of numpy arrays (H, W, C) in RGB order.
        """
        self._predict([rgb_to_bgr(img) for img in images], [img.shape for img in images])

    def _tensor_slice_predictor(self, tile_shape: tuple[int, ...]) -> Callable | None:
        """Use tensor input only for native YOLO tiles that need no letterbox or channel conversion."""
        from ultralytics import YOLO

        predictor = getattr(self.model, "predictor", None)
        if (
            type(self) is UltralyticsDetectionModel
            and type(self.model) is YOLO
            and predictor is not None
            and self.model.task in ("detect", "segment", "obb")
            and getattr(predictor.model, "format", None) == "pt"
            and self.config_path is None
            and predictor.imgsz == list(tile_shape[:2])
            and tile_shape == (self.image_size, self.image_size, 3)
            and tile_shape[0] % max(32, int(predictor.model.stride)) == 0
            and getattr(predictor.model, "channels", 3) == 3
            and not any(self.model.overrides.get(key) for key in ("tile", "visualize", "embed"))
            and all(
                getattr(callback, "__module__", "").startswith("ultralytics.utils.")
                for event, callbacks in self.model.callbacks.items()
                if event.startswith("on_predict")
                for callback in callbacks
            )
        ):
            from sahi.models._ultralytics_tiles import tile_predictor

            standard = self.model.task_map[self.model.task]["predictor"]
            prepared = tile_predictor(standard)
            if type(predictor) in (standard, prepared):
                return partial(self._predict_tensor_tiles, predictor=prepared)
        return None

    def _predict_tensor_tiles(self, tiles: list, slices: list["SlicedImage"], *, predictor: type) -> None:
        """Pass both the CUDA pixels and the original host views to the native task predictor."""
        from sahi.models._ultralytics_tiles import TileSource

        source = TileSource([tile.image[..., ::-1] for tile in slices], tiles)
        self._predict(
            source,
            [tile.image.shape for tile in slices],
            predictor=predictor,
        )

    def _predict(self, images: Any, shapes: list[tuple[int, ...]], *, predictor: type | None = None) -> None:
        """Run the configured predictor and retain the original HWC shapes."""
        if self.model is None:
            raise ValueError("Model is not loaded, load it by calling .load_model()")

        kwargs: dict[str, Any] = {"verbose": False, "conf": self.confidence_threshold, "device": self.device}
        if predictor is not None:
            kwargs["predictor"] = predictor
        if self.config_path is not None:
            kwargs["cfg"] = self.config_path

        if self.image_size is not None:
            kwargs = {"imgsz": self.image_size, **kwargs}

        self._original_predictions = self._extract_predictions(self.model(images, **kwargs))
        self._original_shapes = shapes

    @property
    def category_names(self) -> list:
        """Returns the list of category names from the model.

        Falls back to ``category_mapping`` values when model metadata is
        unavailable (e.g. ONNX models without embedded names).

        Raises:
            ValueError: If neither model names nor category_mapping are available.
        """
        # For ONNX models, names might not be available, use category_mapping
        assert self.model is not None
        if hasattr(self.model, "names") and self.model.names:
            return list(self.model.names.values())
        elif self.category_mapping:
            return list(self.category_mapping.values())
        else:
            raise ValueError("Category names not available. Please provide category_mapping for ONNX models.")

    @property
    def num_categories(self) -> int:
        """Returns number of categories."""
        assert self.model is not None
        if hasattr(self.model, "names") and self.model.names:
            return len(self.model.names)
        elif self.category_mapping:
            return len(self.category_mapping)
        else:
            raise ValueError("Cannot determine number of categories. Please provide category_mapping for ONNX models.")

    @property
    def has_mask(self) -> bool:
        """Returns if model output contains segmentation mask."""
        # Check if model has 'task' attribute (for both .pt and .onnx models)
        assert self.model is not None
        if hasattr(self.model, "overrides") and "task" in self.model.overrides:
            return self.model.overrides["task"] == "segment"
        # For ONNX models, task might be stored differently
        elif hasattr(self.model, "task"):
            return self.model.task == "segment"
        # For ONNX models without task info, check model path
        elif self.model_path and isinstance(self.model_path, str):
            return "seg" in self.model_path.lower()
        return False

    @property
    def is_obb(self) -> bool:
        """Returns if model output contains oriented bounding boxes."""
        # Check if model has 'task' attribute (for both .pt and .onnx models)
        assert self.model is not None
        if hasattr(self.model, "overrides") and "task" in self.model.overrides:
            return self.model.overrides["task"] == "obb"
        # For ONNX models, task might be stored differently
        elif hasattr(self.model, "task"):
            return self.model.task == "obb"
        # For ONNX models without task info, check model path
        elif self.model_path and isinstance(self.model_path, str):
            return "obb" in self.model_path.lower()
        return False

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
        assert self._original_predictions is not None
        assert self._original_shapes is not None
        original_predictions = self._original_predictions

        # YOLOE and YOLO-World can rename their classes with set_classes after loading
        if getattr(self, "_category_mapping_from_model", False):
            self.category_mapping = self._category_mapping_from_model_names()

        # compatibility for sahi v0.8.15
        shift_amount_list_typed: list[list[int | float]] = fix_shift_amount_list(shift_amount_list)
        full_shape_list_typed: list[list[int | float]] | None = fix_full_shape_list(full_shape_list)

        # handle all predictions
        has_mask = self.has_mask
        is_obb = self.is_obb
        category_mapping = self.category_mapping
        assert category_mapping is not None
        object_prediction_list_per_image: list[list[ObjectPrediction]] = []

        for image_ind, image_predictions in enumerate(original_predictions):
            box_tensor = image_predictions[0] if (has_mask or is_obb) else image_predictions.data
            if hasattr(box_tensor, "shape") and not box_tensor.shape[0]:
                object_prediction_list_per_image.append([])
                continue

            boxes = box_tensor.cpu().detach().numpy()
            masks_or_points = image_predictions[1].cpu().detach().numpy() if (has_mask or is_obb) else None
            shift_amount = [int(x) for x in shift_amount_list_typed[image_ind]]
            full_shape = None if full_shape_list_typed is None else [int(x) for x in full_shape_list_typed[image_ind]]
            max_h, max_w = full_shape if full_shape is not None else (None, None)
            image_shape = self._original_shapes[image_ind]
            object_prediction_list: list[ObjectPrediction] = []

            # Process each prediction
            for pred_ind, prediction in enumerate(boxes.tolist()):
                x1, y1, x2, y2 = prediction[:4]
                score = prediction[4]
                category_id = int(prediction[5])
                category_name = category_mapping[str(category_id)]

                # Fix box coordinates
                if max_w is not None and max_h is not None:
                    bbox = [
                        min(max_w, max(0, x1)),
                        min(max_h, max(0, y1)),
                        min(max_w, max(0, x2)),
                        min(max_h, max(0, y2)),
                    ]
                else:
                    bbox = [max(0, x1), max(0, y1), max(0, x2), max(0, y2)]

                # Ignore invalid predictions
                if not (bbox[0] < bbox[2]) or not (bbox[1] < bbox[3]):
                    logger.warning(f"ignoring invalid prediction with bbox: {bbox}")
                    continue

                # Get segmentation or OBB points
                segmentation = None
                if masks_or_points is not None:
                    if has_mask:
                        bool_mask = masks_or_points[pred_ind]
                        # The mask is in the letterboxed model input frame, cut the padding off first
                        mask_height, mask_width = bool_mask.shape[:2]
                        gain = min(mask_height / image_shape[0], mask_width / image_shape[1])
                        content_height = max(round(image_shape[0] * gain), 1)
                        content_width = max(round(image_shape[1] * gain), 1)
                        top = round((mask_height - content_height) / 2 - 0.1)
                        left = round((mask_width - content_width) / 2 - 0.1)
                        bool_mask = bool_mask[top : top + content_height, left : left + content_width]
                        # Resize mask to original image size
                        bool_mask = cv2.resize(bool_mask.astype(np.uint8), (image_shape[1], image_shape[0]))
                        segmentation = get_coco_segmentation_from_bool_mask(bool_mask)
                    else:  # is_obb
                        obb_points = masks_or_points[pred_ind]  # Get OBB points for this prediction
                        segmentation = [obb_points.reshape(-1).tolist()]

                    if len(segmentation) == 0:
                        continue

                # Create and append object prediction
                object_prediction = ObjectPrediction(
                    bbox=bbox,
                    category_id=category_id,
                    score=score,
                    segmentation=segmentation,
                    category_name=category_name,
                    shift_amount=shift_amount,
                    full_shape=list(image_shape[:2]) if full_shape is None else full_shape,  # (height, width)
                )
                object_prediction_list.append(object_prediction)

            object_prediction_list_per_image.append(object_prediction_list)

        self._object_prediction_list_per_image = object_prediction_list_per_image
