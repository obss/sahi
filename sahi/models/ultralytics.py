"""Ultralytics detection model wrapper for SAHI.

Provides integration with Ultralytics YOLO models for object detection,
instance segmentation, and oriented bounding box detection.
"""

from collections.abc import Callable
from contextlib import nullcontext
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
    cpu_workers: int = 1
    _workers: Any = None

    def __init__(
        self,
        *args: Any,
        fuse: bool = False,
        task: str | None = None,
        half: bool = False,
        compile: bool | str = False,
        cpu_workers: int = 1,
        **kwargs: Any,
    ) -> None:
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
            half: If True, run PyTorch weights in FP16 on CUDA, with channels last
                memory layout. Faster than FP32 on most NVIDIA GPUs, mostly on large
                images. Scores and boxes can shift slightly. Default: False.
            compile: Compile the network with ``torch.compile``: True, or a mode such
                as ``"reduce-overhead"``. For detection it only applies to slice
                batches cut on a CUDA device (``image_size`` equal to the slice size
                and ``batch_size`` above 1) and does nothing otherwise. Other tasks
                pass it to Ultralytics. The first calls take longer while it compiles.
                Default: False.
            cpu_workers: Number of slices to run at the same time on the CPU, each on
                one core, for ONNX detection, segmentation and OBB models. 0 uses
                every core. More workers need more memory. Does nothing for other
                weights. Default: 1.
            **kwargs: Arbitrary keyword arguments passed to DetectionModel.
        """
        if cpu_workers < 0:
            raise ValueError(f"cpu_workers must be 0 or higher, got {cpu_workers}")
        self.fuse: bool = fuse
        self.task: str | None = task
        self.half: bool = half
        self.compile: bool | str = compile
        self._compiled_batch = 0
        self._compiled: Any = None
        self.cpu_workers = cpu_workers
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
        self._close_workers()
        self.model = model
        # Build category_mapping from the model's class names unless one was passed in
        if not self.category_mapping:
            self._category_mapping_from_model = True
        if getattr(self, "_category_mapping_from_model", False):
            self.category_mapping = self._category_mapping_from_model_names()

    def unload_model(self) -> None:
        """Unloads the model and stops its CPU workers."""
        self._close_workers()
        super().unload_model()

    def _close_workers(self) -> None:
        """Stop the CPU workers, if there are any."""
        if self._workers is not None:
            self._workers.close()
            self._workers = None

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
        bgr_images = [rgb_to_bgr(img) for img in images]
        shapes = [img.shape for img in images]
        if len(images) == 1 or self._parallel_slices() == 1:
            self._predict(bgr_images, shapes)
            return

        first: list = []
        if self.model.predictor is None:
            # the first prediction sets up the predictor
            self._predict(bgr_images[:1], shapes[:1])
            first = self._original_predictions
        predictor = self.model.predictor
        workers = self._onnx_workers()
        if workers is not None:
            predictor.inference = lambda batch, *args, **kwargs: workers(batch)
        try:
            self._predict(bgr_images[len(first) :], shapes[len(first) :])
        finally:
            vars(predictor).pop("inference", None)
        self._original_predictions = first + self._original_predictions
        self._original_shapes = shapes

    def _parallel_slices(self) -> int:
        """Number of slices to run at the same time on the CPU, 1 when this model runs them the usual way."""
        from ultralytics import YOLO

        if (
            self.cpu_workers == 1
            or str(self.device) != "cpu"
            or not str(self.model_path).endswith(".onnx")
            or self.config_path is not None
            or type(self) is not UltralyticsDetectionModel
            or type(self.model) is not YOLO
            or self.model.task not in ("detect", "segment", "obb")
            or any(self.model.overrides.get(key) for key in ("augment", "tile", "visualize", "embed"))
        ):
            return 1
        if self.cpu_workers:
            return self.cpu_workers
        from sahi.models._ultralytics_tiles import cpu_core_count

        return cpu_core_count()

    def _onnx_workers(self) -> Any:
        """The workers for the network of the current predictor, or None if it can not run on them."""
        network = self.model.predictor.model
        session = getattr(getattr(network, "backend", None), "session", None)
        # a fixed export batch would be filled up with blank images for every slice
        if (
            session is None
            or session.get_providers() != ["CPUExecutionProvider"]
            or not (getattr(network, "dynamic", False) or getattr(network, "batch", None) == 1)
        ):
            return None
        count = self._parallel_slices()
        if self._workers is None or self._workers.network is not network or self._workers.count != count:
            from sahi.models._ultralytics_tiles import OnnxWorkers

            self._close_workers()
            self._workers = OnnxWorkers(network, count, str(self.model_path))
        return self._workers

    def _tensor_slice_predictor(self, tile_shape: tuple[int, ...]) -> Callable | None:
        """Use tensor input only for PyTorch or TensorRT YOLO tiles that need no letterbox or channel conversion."""
        from ultralytics import YOLO

        predictor = getattr(self.model, "predictor", None)
        if (
            type(self) is UltralyticsDetectionModel
            and type(self.model) is YOLO
            and predictor is not None
            and self.model.task in ("detect", "segment", "obb")
            and getattr(predictor.model, "format", None) in ("pt", "engine")
            and self.config_path is None
            # the full image step may have run at another size, which only exports with a fixed size keep
            and (
                predictor.model.format == "pt"
                or getattr(predictor.model, "dynamic", False)
                or predictor.imgsz == list(tile_shape[:2])
            )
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
                if self.model.task == "detect" and not predictor.args.augment:
                    # Short batches are padded to the first batch of this call, not of an earlier one
                    self._compiled_batch = 0
                    return partial(self._detect_tensor_tiles, predictor=predictor)
                return partial(self._predict_tensor_tiles, predictor=prepared)
        return None

    def _detect_tensor_tiles(self, tiles: list, slices: list["SlicedImage"], *, predictor: Any) -> None:
        """Run the predictor's network and NMS on CUDA tiles without its per-batch source, timing and Results steps.

        The network, NMS arguments and box clipping are the ones the detection predictor uses, so the boxes match
        its output, while each batch avoids the predictor's device syncs and result objects.
        """
        import torch
        from ultralytics.utils import nms, ops

        from sahi.models._ultralytics_tiles import tile_batch

        backend = predictor.model
        args = predictor.args
        count = len(tiles)
        network = self._tile_network(backend)
        if network is not backend and count < self._compiled_batch:
            # A compiled network keeps one input shape, so a short last batch is filled with blank tiles
            tiles = tiles + [torch.zeros_like(tiles[0])] * (self._compiled_batch - count)
        else:
            self._compiled_batch = count
        with getattr(predictor, "_lock", nullcontext()), torch.inference_mode():
            batch = tile_batch(
                tiles,
                torch.float16 if getattr(backend, "fp16", False) else torch.float32,
                channels_last=backend.format == "pt",
            )
            try:
                preds = network(batch)
            except Exception as error:  # a compiler or toolchain problem must not stop inference
                if network is backend:
                    raise
                logger.warning(f"torch.compile failed, running the network uncompiled: {error}")
                self._compiled = False
                preds = backend(batch)
            if len(tiles) > count:
                preds = preds[0][:count] if isinstance(preds, (list, tuple)) else preds[:count]
            detections = nms.non_max_suppression(
                preds,
                self.confidence_threshold,
                args.iou,
                args.classes,
                args.agnostic_nms,
                max_det=args.max_det,
                nc=0,
                end2end=getattr(backend, "end2end", False),
            )
            shapes = [tile.image.shape for tile in slices]
            for detection, shape in zip(detections, shapes):
                detection[:, :4] = ops.scale_boxes((batch.shape[2], batch.shape[3]), detection[:, :4], shape)
        self._original_predictions = [detection[:, :6] for detection in detections]
        self._original_shapes = shapes

    def _predict_tensor_tiles(self, tiles: list, slices: list["SlicedImage"], *, predictor: type) -> None:
        """Pass both the CUDA pixels and the original host views to the native task predictor."""
        import torch

        from sahi.models._ultralytics_tiles import TileSource

        backend = self.model.predictor.model
        source = TileSource(
            [tile.image[..., ::-1] for tile in slices],
            tiles,
            torch.float16 if getattr(backend, "fp16", False) else torch.float32,
            # TensorRT reads the input buffer directly, so it needs the dense layout
            channels_last=backend.format == "pt",
        )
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
        kwargs.update(self._speed_overrides())

        self._original_predictions = self._extract_predictions(self.model(images, **kwargs))
        self._original_shapes = shapes

    def _speed_overrides(self) -> dict[str, Any]:
        """Predictor arguments for FP16, channels last and compiling, in the names this Ultralytics release uses."""
        from ultralytics.cfg import DEFAULT_CFG_DICT

        overrides: dict[str, Any] = {}
        if self.half and str(self.device).startswith("cuda"):
            if "quantize" in DEFAULT_CFG_DICT:
                overrides["quantize"] = 16
            else:
                overrides["half"] = True
            if "channels_last" in DEFAULT_CFG_DICT:
                overrides["channels_last"] = True
        # Detection tiles compile the network in SAHI as one static graph; other tasks use Ultralytics' compile
        if self.compile and "compile" in DEFAULT_CFG_DICT and getattr(self.model, "task", None) != "detect":
            overrides["compile"] = self.compile
        return overrides

    def _tile_network(self, backend: Any) -> Callable:
        """The network that runs detection tiles: the PyTorch model compiled once with static shapes, if asked."""
        if not self.compile or backend.format != "pt" or self._compiled is False:
            return backend
        net = backend.backend.model
        if self._compiled is None or self._compiled[0] is not net:
            import torch

            mode = "default" if self.compile is True else self.compile
            self._compiled = (net, torch.compile(net, mode=mode, dynamic=False))
        return self._compiled[1]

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
