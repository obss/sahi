"""Base class for all detection models in SAHI.

Provides a unified interface for loading, inference, and prediction conversion
across different detection frameworks.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from sahi.annotation import Category
from sahi.logger import logger
from sahi.prediction import ObjectPrediction
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list
from sahi.utils.import_utils import check_requirements
from sahi.utils.torch_utils import empty_cuda_cache, select_device

if TYPE_CHECKING:
    from sahi.slicing import SlicedImage, SliceImageResult


class DetectionModel:
    """Base class for all detection models in SAHI.

    Subclasses must implement ``load_model``, ``perform_inference``, and
    ``_create_object_prediction_list_from_original_predictions`` to integrate
    a new detection framework. The base class handles device management,
    dependency checking, category remapping, and the public prediction API.
    """

    required_packages: list[str] | None = None
    requires_contiguous_input: bool = True
    # slice and batch settings that sliced prediction uses for the arguments that are not given
    preset: Mapping[str, Any] = MappingProxyType({})

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Give a new inference implementation contiguous images unless it explicitly opts out."""
        super().__init_subclass__(**kwargs)
        if (
            "requires_contiguous_input" not in vars(cls)
            and {"perform_inference", "perform_batch_inference"} & vars(cls).keys()
        ):
            cls.requires_contiguous_input = True

    def __init__(
        self,
        model_path: str | None = None,
        model: Any | None = None,
        config_path: str | None = None,
        device: str | None = None,
        mask_threshold: float = 0.5,
        confidence_threshold: float = 0.3,
        category_mapping: dict | None = None,
        category_remapping: dict | None = None,
        load_at_init: bool = True,
        image_size: int | None = None,
    ) -> None:
        """Init object detection/instance segmentation model.

        Args:
            model_path: str
                Path for the instance segmentation model weight
            model: Any
                A pre-loaded detection model instance.
            config_path: str
                Path for the mmdetection instance segmentation model config file
            device: Torch device, "cpu", "mps", "cuda", "cuda:0", "cuda:1", etc.
            mask_threshold: float
                Value to threshold mask pixels, should be between 0 and 1
            confidence_threshold: float
                All predictions with score < confidence_threshold will be discarded
            category_mapping: dict: str to str
                Mapping from category id (str) to category name (str) e.g. {"1": "pedestrian"}
            category_remapping: dict: str to int
                Remap category ids after performing inference. Keys are the model's category ids as strings, values
                the new ids, e.g. {"0": 3}. Category names are kept. Every predicted id needs a key.
            load_at_init: bool
                If True, automatically loads the model at initialization
            image_size: int
                Inference input size.
        """
        self.model_path = model_path
        self.config_path = config_path
        self.model: Any = None
        self.mask_threshold = mask_threshold
        self.confidence_threshold = confidence_threshold
        self.category_mapping = category_mapping
        self.category_remapping = category_remapping
        self.image_size = image_size
        self._original_predictions: Any = None
        self._object_prediction_list_per_image: list[list[ObjectPrediction]] | None = None
        self._batch_images: list[np.ndarray] | None = None
        self._original_shapes: list[tuple[int, ...]] | None = None
        self.set_device(device)

        # automatically ensure dependencies
        self.check_dependencies()

        # automatically load model if load_at_init is True
        if load_at_init:
            if model:
                self.set_model(model)
            else:
                self.load_model()

    def check_dependencies(self, packages: list[str] | None = None) -> None:
        """Ensures required dependencies are installed.

        If 'packages' is None, uses self.required_packages. Subclasses may still call with a custom list for dynamic
        needs.
        """
        pkgs = packages if packages is not None else getattr(self, "required_packages", [])
        if pkgs:
            check_requirements(pkgs)

    def load_model(self) -> None:
        """Load the detection model from disk and assign it to ``self.model``.

        Subclasses must override this method. The implementation should use
        ``self.model_path``, ``self.config_path``, and ``self.device`` to
        construct the underlying model object and store it in ``self.model``.
        """
        raise NotImplementedError()

    def set_model(self, model: Any, **kwargs: Any) -> None:
        """Set an already-instantiated model as the underlying detection model.

        Subclasses must override this method to assign ``model`` to
        ``self.model`` and perform any additional setup (e.g. category mapping).

        Args:
            model: Any
                A pre-loaded detection model instance.
            **kwargs: Any
                Additional keyword arguments for subclass-specific setup.
        """
        raise NotImplementedError()

    def set_device(self, device: str | None = None) -> None:
        """Sets the device pytorch should use for the model.

        Args:
            device: Torch device, "cpu", "mps", "cuda", "cuda:0", "cuda:1", etc.
        """
        self.device = select_device(device)

    def unload_model(self) -> None:
        """Unloads the model from CPU/GPU."""
        self.model = None
        empty_cuda_cache()

    def perform_inference(self, image: np.ndarray) -> None:
        """Run inference on a single image and store raw predictions.

        Subclasses must override this method. The implementation should run
        the model on ``image`` and assign the raw results to
        ``self._original_predictions``.

        Args:
            image: np.ndarray
                A numpy array (H, W, C) containing the image to run inference on.
        """
        raise NotImplementedError()

    def _tensor_slice_predictor(self, tile_shape: tuple[int, ...]) -> Callable | None:
        """Return an inference function accepting CUDA HWC views and their source tiles, if supported."""
        return None

    def perform_batch_inference(self, images: list[np.ndarray]) -> None:
        """Performs inference on a batch of images.

        Subclasses can override this for native batch support (e.g.
        ``UltralyticsDetectionModel`` passes the full list to YOLO for
        true GPU batching, ``HuggingfaceDetectionModel`` feeds all images
        to the processor in one call).

        The default does **not** run inference here.  It stores images so
        that ``convert_original_predictions`` can call ``perform_inference``
        per image, preserving each model's ``_original_predictions`` format.
        Subclasses with native batch support override this to run inference
        immediately.

        Args:
            images: list[np.ndarray]
                List of numpy arrays (H, W, C) to run inference on.
        """
        self._batch_images = images
        self._original_shapes = [img.shape for img in images]

    def _create_object_prediction_list_from_original_predictions(
        self,
        shift_amount_list: list[list[int | float]] | None = [[0, 0]],
        full_shape_list: list[list[int | float]] | None = None,
    ) -> None:
        """Convert raw predictions to a list of ObjectPrediction instances.

        Subclasses must override this method. The implementation should read
        ``self._original_predictions``, convert each raw prediction into an
        ``ObjectPrediction``, and store the result in
        ``self._object_prediction_list_per_image``. ``self.mask_threshold``
        may be used to threshold segmentation masks.

        Args:
            shift_amount_list: list of list
                Per-image pixel shifts for mapping sliced predictions back to
                the full image, in the form ``[[shift_x, shift_y], ...]``.
            full_shape_list: list of list
                Per-image full image dimensions after shifting, in the form
                ``[[height, width], ...]``.
        """
        raise NotImplementedError()

    @staticmethod
    def _shift_and_full_shape(
        shift_amount_list: Sequence | None, full_shape_list: Sequence | None, image_ind: int = 0
    ) -> tuple[list[int], list[int] | None]:
        """Return the shift amount and the full shape of one image as integers."""
        shifts, shapes = fix_shift_amount_list(shift_amount_list), fix_full_shape_list(full_shape_list)
        shift_amount = [int(x) for x in shifts[image_ind]] if shifts else [0, 0]
        return shift_amount, [int(x) for x in shapes[image_ind]] if shapes else None

    @staticmethod
    def _clip_bbox(bbox: Sequence[float], full_shape: Sequence[int] | None) -> list[float] | None:
        """Return the part of a [x1, y1, x2, y2] box inside the image, or None with a warning when it is empty."""
        x1, y1, x2, y2 = (max(0, value) for value in bbox)
        if full_shape is not None:
            height, width = full_shape
            x1, y1, x2, y2 = min(width, x1), min(height, y1), min(width, x2), min(height, y2)
        if x1 < x2 and y1 < y2:
            return [x1, y1, x2, y2]
        logger.warning(f"ignoring invalid prediction with bbox: {[x1, y1, x2, y2]}")
        return None

    @staticmethod
    def _decode_rle(rle: Any) -> np.ndarray:
        """Return the mask of a COCO run-length encoding."""
        try:
            from pycocotools import mask as mask_utils
        except ImportError as e:
            raise ValueError(
                "Can not decode rle mask. Please install pycocotools. ex: 'pip install pycocotools'"
            ) from e
        return mask_utils.decode(rle)

    def _apply_category_remapping(self) -> None:
        """Applies category remapping based on mapping given in self.category_remapping."""
        # confirm self.category_remapping is not None
        if self.category_remapping is None:
            raise ValueError("self.category_remapping cannot be None")
        # remap categories
        if not isinstance(self._object_prediction_list_per_image, list):
            logger.error(
                f"Unknown type for self._object_prediction_list_per_image: "
                f"{type(self._object_prediction_list_per_image)}"
            )
            return
        for object_prediction_list in self._object_prediction_list_per_image:
            for object_prediction in object_prediction_list:
                old_category_id_str = str(object_prediction.category.id)
                if old_category_id_str not in self.category_remapping:
                    raise ValueError(
                        f"category_remapping has no entry for category id {old_category_id_str!r} "
                        f"({object_prediction.category.name!r}). Its keys are the model's category ids as strings "
                        f'and its values the new ids, e.g. {{"0": 3}}.'
                    )
                new_category_id_int = self.category_remapping[old_category_id_str]
                object_prediction.category = Category(id=new_category_id_int, name=object_prediction.category.name)

    def convert_original_predictions(
        self,
        shift_amount: Sequence[Sequence[float]] | Sequence[float] | None = [[0, 0]],
        full_shape: Sequence[Sequence[float]] | Sequence[float] | None = None,
    ) -> None:
        """Convert raw predictions to ObjectPrediction lists.

        Should be called after ``perform_inference`` or ``perform_batch_inference``.

        When the default (sequential) ``perform_batch_inference`` was used,
        this method runs inference + conversion one image at a time so that
        each model's internal ``_original_predictions`` format is preserved.

        Args:
            shift_amount: Per-image shift amounts ``[[shift_x, shift_y], ...]``
                or a single ``[shift_x, shift_y]`` for one image.
            full_shape: Per-image full image sizes ``[[height, width], ...]``
                or a single ``[height, width]`` for one image.
        """
        shift_amount_list = fix_shift_amount_list(shift_amount)
        full_shape_list = fix_full_shape_list(full_shape)

        batch_images = getattr(self, "_batch_images", None)
        if batch_images is not None:
            all_preds: list[list[ObjectPrediction]] = []
            for i, image in enumerate(batch_images):
                self.perform_inference(np.ascontiguousarray(image) if self.requires_contiguous_input else image)
                sa: list[list[int | float]] = [shift_amount_list[i]] if shift_amount_list else [[0, 0]]
                fs: list[list[int | float]] | None = [full_shape_list[i]] if full_shape_list else None
                self._create_object_prediction_list_from_original_predictions(
                    shift_amount_list=sa,
                    full_shape_list=fs,
                )
                if self.category_remapping:
                    self._apply_category_remapping()
                all_preds.extend(self._object_prediction_list_per_image or [])
            self._object_prediction_list_per_image = all_preds
            self._batch_images = None  # clear deferred state
            return

        # Standard single-image path
        self._create_object_prediction_list_from_original_predictions(
            shift_amount_list=shift_amount_list,
            full_shape_list=full_shape_list,
        )
        if self.category_remapping:
            self._apply_category_remapping()

    @property
    def object_prediction_list(self) -> list[ObjectPrediction]:
        """Returns the object predictions for the first image.

        This is a convenience accessor for single-image inference. For batch
        inference results, use ``object_prediction_list_per_image`` instead.
        """
        if self._object_prediction_list_per_image is None:
            return []
        if len(self._object_prediction_list_per_image) == 0:
            return []
        return self._object_prediction_list_per_image[0]

    @property
    def object_prediction_list_per_image(self) -> list[list[ObjectPrediction]]:
        """Returns object predictions grouped by image.

        Each element is a list of ``ObjectPrediction`` instances for the
        corresponding image in the batch.
        """
        return self._object_prediction_list_per_image or []

    @property
    def original_predictions(self) -> Any:
        """Returns the raw predictions from the underlying model.

        The format is model-specific and is set by ``perform_inference`` or
        ``perform_batch_inference``.
        """
        return self._original_predictions


def predict_slice_batches(
    model: DetectionModel, result: "SliceImageResult", batch_size: int, indices: Iterable[int]
) -> Iterator[list["SlicedImage"]]:
    """Run inference for each batch and release any device frame before the full-image pass."""
    frame = result.original_image
    tiles = result.sliced_image_list
    infer_tensors = None
    prepare = getattr(model, "_tensor_slice_predictor", None)
    if (
        prepare is not None
        and batch_size > 1
        and len(tiles) > 1
        and str(model.device).startswith("cuda")
        and frame is not None
        and frame.dtype == np.uint8
    ):
        infer_tensors = prepare(tiles[0].image.shape)
    contiguous = getattr(model, "requires_contiguous_input", True)
    if infer_tensors is None:
        for i in indices:
            batch = tiles[i * batch_size : (i + 1) * batch_size]
            model.perform_batch_inference([np.ascontiguousarray(t.image) if contiguous else t.image for t in batch])
            yield batch
        return

    import torch

    frame = np.require(frame, requirements=["C", "W"])
    # Upload the whole frame once when it is no larger than two input batches. A larger frame is
    # uploaded one band of rows per batch, so device memory stays bounded on very large images.
    whole = frame.nbytes <= 2 * batch_size * tiles[0].image.nbytes
    device_frame = torch.from_numpy(frame).to(model.device) if whole else None
    # Bands go through their own stream: a copy from pageable memory on the compute stream would
    # first wait for the previous batch to finish, so the next batch could not be queued meanwhile.
    upload_stream = None if whole else torch.cuda.Stream(device=model.device)
    for i in indices:
        batch = tiles[i * batch_size : (i + 1) * batch_size]
        top = 0
        source = device_frame
        if source is None:
            top = min(tile.starting_pixel[1] for tile in batch)
            bottom = max(tile.starting_pixel[1] + tile.image.shape[0] for tile in batch)
            assert upload_stream is not None
            with torch.cuda.stream(upload_stream):
                source = torch.from_numpy(frame[top:bottom]).to(model.device)
            compute_stream = torch.cuda.current_stream(model.device)
            compute_stream.wait_stream(upload_stream)
            source.record_stream(compute_stream)
        tensor_tiles = []
        for tile in batch:
            x, y = tile.starting_pixel
            height, width = tile.image.shape[:2]
            tensor_tiles.append(source[y - top : y - top + height, x : x + width])
        infer_tensors(tensor_tiles, batch)
        yield batch
