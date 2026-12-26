"""Automatic model loading utilities."""

from sahi.models.base import DetectionModel
from sahi.presets import load_preset
from sahi.utils.file import import_model_class

MODEL_TYPE_TO_MODEL_CLASS_NAME = {
    "ultralytics": "UltralyticsDetectionModel",
    "rtdetr": "RTDetrDetectionModel",
    "libreyolo": "LibreYoloDetectionModel",
    "mmdet": "MmdetDetectionModel",
    "yolov5": "Yolov5DetectionModel",
    "detectron2": "Detectron2DetectionModel",
    "huggingface": "HuggingfaceDetectionModel",
    "huggingface_segmentation": "HuggingfaceSegmentationModel",
    "torchvision": "TorchVisionDetectionModel",
    "roboflow": "RoboflowDetectionModel",
    "yolo-world": "YOLOWorldDetectionModel",
    "yoloe": "YOLOEDetectionModel",
    "sam3": "SAM3DetectionModel",
}

ULTRALYTICS_MODEL_NAMES = ["yolov8", "yolov11", "yolo11", "yolo26", "ultralytics"]


class AutoDetectionModel:
    """Automatic detection model loader."""

    @staticmethod
    def from_pretrained(
        model_type: str,
        model_path: str | None = None,
        model: object | None = None,
        config_path: str | None = None,
        device: str | None = None,
        mask_threshold: float = 0.5,
        confidence_threshold: float = 0.3,
        category_mapping: dict | None = None,
        category_remapping: dict | None = None,
        load_at_init: bool = True,
        image_size: int | None = None,
        preset: str | None = None,
        **kwargs: object,
    ) -> DetectionModel:
        """Load a DetectionModel from given path.

        Args:
            model_type: str
                Name of the detection framework (example: "ultralytics", "huggingface", "torchvision")
            model_path: str
                Path of the detection model (ex. 'model.pt')
            model: Any
                A pre-initialized model instance, if available
            config_path: str
                Path of the config file (ex. 'mmdet/configs/cascade_rcnn_r50_fpn_1x.py')
            device: str
                Device, "cpu" or "cuda:0"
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
            preset: str
                Settings for one goal: "balanced", "fast", "precise" or a YAML file. None (default) changes nothing.
                ``get_sliced_prediction`` uses them too, and arguments you pass yourself always win.
            **kwargs: object
                Additional keyword arguments to pass to the model.

        Returns:
            Returns an instance of a DetectionModel

        Raises:
            ImportError: If given {model_type} framework is not installed
        """
        if model_type in ULTRALYTICS_MODEL_NAMES:
            model_type = "ultralytics"
        model_class_name = MODEL_TYPE_TO_MODEL_CLASS_NAME[model_type]
        DetectionModel = import_model_class(model_type, model_class_name)

        settings = load_preset(preset) if preset is not None else {}
        model_settings = {name: settings.pop(name) for name in ("image_size", "half") if name in settings}
        # the input sizes are tuned for the models that run through Ultralytics, YOLO and RT-DETR
        if any(cls.__name__ == "UltralyticsDetectionModel" for cls in DetectionModel.__mro__):
            preset_image_size = model_settings.pop("image_size", None)
            image_size = preset_image_size if image_size is None else image_size
            kwargs = {**model_settings, **kwargs}
        else:
            settings.pop("standard_pred_image_size", None)

        detection_model = DetectionModel(
            model_path=model_path,
            model=model,
            config_path=config_path,
            device=device,
            mask_threshold=mask_threshold,
            confidence_threshold=confidence_threshold,
            category_mapping=category_mapping,
            category_remapping=category_remapping,
            load_at_init=load_at_init,
            image_size=image_size,
            **kwargs,
        )
        if settings:
            detection_model.preset = settings
        return detection_model
