"""COCO dataset format utilities and classes for handling annotations and predictions."""

import copy
import os
import random
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from sahi.logger import logger
from sahi.utils.cv import get_bool_mask_from_rle, get_coco_segmentation_from_bool_mask
from sahi.utils.file import is_colab, load_json, load_yaml, save_json, save_yaml
from sahi.utils.polygon import clean_polygons, clip_polygons, polygon_areas, polygon_bounds
from sahi.utils.progress import progress

_TCocoCategory = TypeVar("_TCocoCategory", bound="CocoCategory")
_TCocoAnnotation = TypeVar("_TCocoAnnotation", bound="CocoAnnotation")
_TCocoPrediction = TypeVar("_TCocoPrediction", bound="CocoPrediction")
_TCocoImage = TypeVar("_TCocoImage", bound="CocoImage")
_TCocoVidImage = TypeVar("_TCocoVidImage", bound="CocoVidImage")
_TCoco = TypeVar("_TCoco", bound="Coco")


class CocoCategory:
    """COCO formatted category."""

    def __init__(self, id: int = 0, name: str | None = None, supercategory: str | None = None) -> None:
        """Initialize a COCO category.

        Args:
            id: Category ID.
            name: Category name.
            supercategory: Supercategory name.
        """
        self.id = int(id)
        self.name = name
        self.supercategory = supercategory if supercategory else name

    @classmethod
    def from_coco_category(cls: type[_TCocoCategory], category: dict) -> _TCocoCategory:
        """Create CocoCategory object using coco category.

        Args:
            category: Dict
                {"supercategory": "person", "id": 1, "name": "person"},
        """
        return cls(
            id=category["id"],
            name=category["name"],
            supercategory=category["supercategory"] if "supercategory" in category else category["name"],
        )

    @property
    def json(self) -> dict:
        """Get category as COCO formatted dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "supercategory": self.supercategory,
        }

    def __repr__(self) -> str:
        """Return string representation of the category."""
        return f"""CocoCategory<
    id: {self.id},
    name: {self.name},
    supercategory: {self.supercategory}>"""


def _get_polygon_segmentation(annotation_dict: dict) -> list[list[float]]:
    """Return the polygons of a COCO annotation dict, or an empty list when it has only a box."""
    segmentation = annotation_dict.get("segmentation")
    if isinstance(segmentation, dict):
        return get_coco_segmentation_from_bool_mask(get_bool_mask_from_rle(segmentation))
    return segmentation or []


class CocoAnnotation:
    """COCO formatted annotation."""

    @classmethod
    def from_coco_segmentation(
        cls: type[_TCocoAnnotation],
        segmentation: list[list[float]] | list[list[int]],
        category_id: int,
        category_name: str,
        iscrowd: int = 0,
    ) -> _TCocoAnnotation:
        """Create CocoAnnotation object using coco segmentation.

        Args:
            segmentation: List[List]
                `[[1, 1, 325, 125, 250, 200, 5, 200]]`
            category_id: int
                Category id of the annotation
            category_name: str
                Category name of the annotation
            iscrowd: int
                0 or 1
        """
        return cls(
            segmentation=segmentation,
            category_id=category_id,
            category_name=category_name,
            iscrowd=iscrowd,
        )

    @classmethod
    def from_coco_bbox(
        cls: type[_TCocoAnnotation],
        bbox: list[float] | list[int],
        category_id: int,
        category_name: str,
        iscrowd: int = 0,
    ) -> _TCocoAnnotation:
        """Create CocoAnnotation object using coco bbox.

        Args:
            bbox: List
                [xmin, ymin, width, height]
            category_id: int
                Category id of the annotation
            category_name: str
                Category name of the annotation
            iscrowd: int
                0 or 1
        """
        return cls(
            bbox=bbox,
            category_id=category_id,
            category_name=category_name,
            iscrowd=iscrowd,
        )

    @classmethod
    def from_coco_annotation_dict(
        cls: type[_TCocoAnnotation], annotation_dict: dict, category_name: str | None = None
    ) -> _TCocoAnnotation:
        """Create CocoAnnotation object from category name and COCO formatted annotation dict.

        Creates object from COCO formatted annotation dict with fields "bbox", "segmentation", "category_id".

        Args:
            category_name: str
                Category name of the annotation
            annotation_dict: dict
                COCO formatted annotation dict (with fields "bbox", "segmentation", "category_id").
                An RLE segmentation is converted to polygons.
        """
        segmentation = _get_polygon_segmentation(annotation_dict)
        if segmentation:
            return cls(
                segmentation=segmentation,
                bbox=annotation_dict.get("bbox"),
                category_id=annotation_dict["category_id"],
                category_name=category_name,
                iscrowd=annotation_dict.get("iscrowd", 0),
            )
        else:
            return cls(
                bbox=annotation_dict["bbox"],
                category_id=annotation_dict["category_id"],
                category_name=category_name,
                iscrowd=annotation_dict.get("iscrowd", 0),
            )

    def __init__(
        self,
        category_id: int,
        category_name: str | None = None,
        segmentation: list[list[float]] | list[list[int]] | None = None,
        bbox: list[float] | list[int] | None = None,
        image_id: int | None = None,
        iscrowd: int = 0,
    ) -> None:
        """Create coco annotation object using bbox or segmentation.

        Args:
            segmentation: List[List]
                `[[1, 1, 325, 125, 250, 200, 5, 200]]`
            bbox: List
                [xmin, ymin, width, height]
            category_id: int
                Category id of the annotation
            category_name: str
                Category name of the annotation
            image_id: int
                Image ID of the annotation
            iscrowd: int
                0 or 1
        """
        if bbox is None and segmentation is None:
            raise ValueError("you must provide a bbox or polygon")

        self._segmentation = segmentation
        self._category_id = category_id
        self._category_name = category_name
        self._image_id = image_id
        self._iscrowd = iscrowd
        self._area: float | None = None  # measured when it is needed

        self._polygons = clean_polygons(segmentation or [])
        if not segmentation and not bbox:
            raise TypeError("Coco bounding box not set")
        if not self._polygons and bbox:
            # the segmentation is missing or has no polygon with an area, e.g. [[]]
            self._segmentation = None
            x, y, width, height = bbox
            self._polygons = clean_polygons([[x, y, x, y + height, x + width, y + height, x + width, y]])
            self._area = float(abs(width * height))

    def get_sliced_coco_annotation(self, slice_bbox: list[int]) -> "CocoAnnotation":
        """Get the annotation sliced by a bounding box.

        Args:
            slice_bbox: Bounding box to slice with as [xmin, ymin, xmax, ymax].

        Returns:
            CocoAnnotation: The sliced annotation.
        """
        polygons = clip_polygons(self._polygons, slice_bbox)
        xmin, ymin = slice_bbox[:2]
        sliced = CocoAnnotation(
            bbox=[0, 0, 0, 0],
            category_id=self.category_id,
            category_name=self.category_name or "",
            iscrowd=self.iscrowd,
        )
        # an annotation that lies inside the slice keeps its area
        sliced._area = self._area if polygons is self._polygons else None
        sliced._polygons = [
            [coord - (ymin if i % 2 else xmin) for i, coord in enumerate(polygon)] for polygon in polygons
        ]
        # an annotation that only has a box stays one, its rectangle is not a segmentation
        sliced._segmentation = sliced._polygons if self._segmentation else None
        return sliced

    @property
    def area(self) -> float:
        """Returns area of annotation polygon (or bbox if no polygon available)."""
        if self._area is None:
            measure_areas([self])
        # a whole number can end up just below itself, 12021.999999999998 is 12022
        return int((self._area or 0) + 1e-6)

    @property
    def bbox(self) -> list[float]:
        """Returns coco formatted bbox of the annotation as [xmin, ymin, width, height]."""
        if not self._polygons:
            return []
        xmin, ymin, xmax, ymax = polygon_bounds(self._polygons)
        return [xmin, ymin, xmax - xmin, ymax - ymin]

    @property
    def segmentation(self) -> list[list[float]]:
        """Returns coco formatted segmentation of the annotation as `[[1, 1, 325, 125, 250, 200, 5, 200]]`."""
        return [polygon.copy() for polygon in self._polygons] if self._segmentation else []

    @property
    def category_id(self) -> int:
        """Returns category id of the annotation as int."""
        return self._category_id

    @category_id.setter
    def category_id(self, i: int) -> None:
        if not isinstance(i, int):
            raise Exception("category_id must be an integer")
        self._category_id = i

    @property
    def image_id(self) -> int | None:
        """Returns image id of the annotation as int."""
        return self._image_id

    @image_id.setter
    def image_id(self, i: int) -> None:
        if not isinstance(i, int):
            raise Exception("image_id must be an integer")
        self._image_id = i

    @property
    def category_name(self) -> str | None:
        """Returns category name of the annotation as str."""
        return self._category_name

    @category_name.setter
    def category_name(self, n: str) -> None:
        if not isinstance(n, str):
            raise Exception("category_name must be a string")
        self._category_name = n

    @property
    def iscrowd(self) -> int:
        """Returns iscrowd info of the annotation."""
        return self._iscrowd

    @property
    def json(self) -> dict:
        """Get annotation as COCO formatted dictionary."""
        return {
            "image_id": self.image_id,
            "bbox": self.bbox,
            "category_id": self.category_id,
            "segmentation": self.segmentation,
            "iscrowd": self.iscrowd,
            "area": self.area,
        }

    def __repr__(self) -> str:
        """Return string representation of the annotation."""
        return f"""CocoAnnotation<
    image_id: {self.image_id},
    bbox: {self.bbox},
    segmentation: {self.segmentation},
    category_id: {self.category_id},
    category_name: {self.category_name},
    iscrowd: {self.iscrowd},
    area: {self.area}>"""


def measure_areas(annotations: list[CocoAnnotation]) -> None:
    """Measure the annotations without a known area in one go, which is faster than one at a time."""
    pending = [annotation for annotation in annotations if getattr(annotation, "_area", 0) is None]
    for annotation, area in zip(pending, polygon_areas([annotation._polygons for annotation in pending]).tolist()):
        annotation._area = area


class CocoPrediction(CocoAnnotation):
    """Class for handling predictions in coco format."""

    @classmethod
    def from_coco_segmentation(  # ty: ignore[incompatible-method-override]
        cls: type[_TCocoPrediction],
        segmentation: list[list[float]] | list[list[int]],
        category_id: int,
        category_name: str,
        score: float,
        iscrowd: int = 0,
        image_id: int | None = None,
    ) -> _TCocoPrediction:
        """Create CocoAnnotation object using coco segmentation.

        Args:
            segmentation: List[List]
                `[[1, 1, 325, 125, 250, 200, 5, 200]]`
            category_id: int
                Category id of the annotation
            category_name: str
                Category name of the annotation
            score: float
                Prediction score between 0 and 1
            iscrowd: int
                0 or 1
            image_id: Image ID of the prediction.
        """
        return cls(
            segmentation=segmentation,
            category_id=category_id,
            category_name=category_name,
            score=score,
            iscrowd=iscrowd,
            image_id=image_id,
        )

    @classmethod
    def from_coco_bbox(  # ty: ignore[incompatible-method-override]
        cls: type[_TCocoPrediction],
        bbox: list[float] | list[int],
        category_id: int,
        category_name: str,
        score: float,
        iscrowd: int = 0,
        image_id: int | None = None,
    ) -> _TCocoPrediction:
        """Create CocoAnnotation object using coco bbox.

        Args:
            bbox: List
                [xmin, ymin, width, height]
            category_id: int
                Category id of the annotation
            category_name: str
                Category name of the annotation
            score: float
                Prediction score between 0 and 1
            iscrowd: int
                0 or 1
            image_id: Image ID of the prediction.
        """
        return cls(
            bbox=bbox,
            category_id=category_id,
            category_name=category_name,
            score=score,
            iscrowd=iscrowd,
            image_id=image_id,
        )

    @classmethod
    def from_coco_annotation_dict(  # ty: ignore[incompatible-method-override]
        cls: type[_TCocoPrediction],
        category_name: str,
        annotation_dict: dict,
        score: float,
        image_id: int | None = None,
    ) -> _TCocoPrediction:
        """Create CocoAnnotation object from category name and COCO formatted annotation dict.

        Creates object from COCO formatted annotation dict with fields "bbox", "segmentation", "category_id".

        Args:
            category_name: str
                Category name of the annotation
            annotation_dict: dict
                COCO formatted annotation dict (with fields "bbox", "segmentation", "category_id").
                An RLE segmentation is converted to polygons.
            score: float
                Prediction score between 0 and 1
            image_id: Image ID of the prediction.
        """
        segmentation = _get_polygon_segmentation(annotation_dict)
        if segmentation:
            return cls(
                segmentation=segmentation,
                bbox=annotation_dict.get("bbox"),
                category_id=annotation_dict["category_id"],
                category_name=category_name,
                score=score,
                image_id=image_id,
                iscrowd=annotation_dict.get("iscrowd", 0),
            )
        else:
            return cls(
                bbox=annotation_dict["bbox"],
                category_id=annotation_dict["category_id"],
                category_name=category_name,
                score=score,
                image_id=image_id,
                iscrowd=annotation_dict.get("iscrowd", 0),
            )

    def __init__(
        self,
        segmentation: list[list[float]] | list[list[int]] | None = None,
        bbox: list[float] | list[int] | None = None,
        category_id: int = 0,
        category_name: str = "",
        image_id: int | None = None,
        score: float | None = None,
        iscrowd: int = 0,
    ) -> None:
        """Initialize a COCO prediction object.

        Args:
            segmentation: List[List]
                `[[1, 1, 325, 125, 250, 200, 5, 200]]`
            bbox: List
                [xmin, ymin, width, height]
            category_id: int
                Category id of the annotation
            category_name: str
                Category name of the annotation
            image_id: int
                Image ID of the annotation
            score: float
                Prediction score between 0 and 1
            iscrowd: int
                0 or 1.
        """
        self.score = score
        super().__init__(
            segmentation=segmentation,
            bbox=bbox,
            category_id=category_id,
            category_name=category_name,
            image_id=image_id,
            iscrowd=iscrowd,
        )

    @property
    def json(self) -> dict:
        """Get prediction as COCO formatted dictionary."""
        return {
            "image_id": self.image_id,
            "bbox": self.bbox,
            "score": self.score,
            "category_id": self.category_id,
            "category_name": self.category_name,
            "segmentation": self.segmentation,
            "iscrowd": self.iscrowd,
            "area": self.area,
        }

    def __repr__(self) -> str:
        """Return string representation of the prediction."""
        return f"""CocoPrediction<
    image_id: {self.image_id},
    bbox: {self.bbox},
    segmentation: {self.segmentation},
    score: {self.score},
    category_id: {self.category_id},
    category_name: {self.category_name},
    iscrowd: {self.iscrowd},
    area: {self.area}>"""


class CocoVidAnnotation(CocoAnnotation):
    """COCOVid formatted annotation.

    https://github.com/open-mmlab/mmtracking/blob/master/docs/tutorials/customize_dataset.md#the-cocovid-annotation-file
    """

    def __init__(
        self,
        category_id: int,
        category_name: str,
        bbox: list[float] | list[int],
        image_id: int | None = None,
        instance_id: int | None = None,
        iscrowd: int = 0,
        id: int | None = None,
    ) -> None:
        """Initialize a COCOVid annotation object.

        Args:
            category_id: Category id of the annotation.
            category_name: Category name of the annotation.
            bbox: List [xmin, ymin, width, height].
            image_id: Image ID of the annotation.
            instance_id: Instance id used for tracking.
            iscrowd: 0 or 1.
            id: Annotation id.
        """
        super().__init__(
            bbox=bbox,
            category_id=category_id,
            category_name=category_name,
            image_id=image_id,
            iscrowd=iscrowd,
        )
        self.instance_id = instance_id
        self.id = id

    @property
    def json(self) -> dict:
        """Get annotation as COCOVid formatted dictionary."""
        return {
            "id": self.id,
            "image_id": self.image_id,
            "bbox": self.bbox,
            "segmentation": self.segmentation,
            "category_id": self.category_id,
            "category_name": self.category_name,
            "instance_id": self.instance_id,
            "iscrowd": self.iscrowd,
            "area": self.area,
        }

    def __repr__(self) -> str:
        """Return string representation of the annotation."""
        return f"""CocoAnnotation<
    id: {self.id},
    image_id: {self.image_id},
    bbox: {self.bbox},
    segmentation: {self.segmentation},
    category_id: {self.category_id},
    category_name: {self.category_name},
    instance_id: {self.instance_id},
    iscrowd: {self.iscrowd},
    area: {self.area}>"""


class CocoImage:
    """COCO formatted image."""

    @classmethod
    def from_coco_image_dict(cls: type[_TCocoImage], image_dict: dict) -> _TCocoImage:
        """Create CocoImage object from COCO formatted image dict.

        Creates object from COCO formatted image dict with fields "id", "file_name", "height" and "width".

        Args:
            image_dict: dict
                COCO formatted image dict (with fields "id", "file_name", "height" and "weight")
        """
        return cls(
            id=image_dict["id"],
            file_name=image_dict["file_name"],
            height=image_dict["height"],
            width=image_dict["width"],
        )

    def __init__(self, file_name: str, height: int, width: int, id: int | None = None) -> None:
        """Create CocoImage object.

        Args:
            id: int
                Image id
            file_name: str
                Image path
            height: int
                Image height in pixels
            width: int
                Image width in pixels
        """
        self.id = int(id) if id else id
        self.file_name = file_name
        self.height = int(height)
        self.width = int(width)
        self.annotations: list[CocoAnnotation] = []  # list of CocoAnnotation that belong to this image
        self.predictions: list[CocoPrediction] = []  # list of CocoPrediction that belong to this image

    def add_annotation(self, annotation: CocoAnnotation) -> None:
        """Add annotation to this CocoImage instance.

        Args:
            annotation: CocoAnnotation object to add.
        """
        if not isinstance(annotation, CocoAnnotation):
            raise TypeError("annotation must be a CocoAnnotation instance")
        self.annotations.append(annotation)

    def add_prediction(self, prediction: CocoPrediction) -> None:
        """Add prediction to this CocoImage instance.

        Args:
            prediction: CocoPrediction object to add.
        """
        if not isinstance(prediction, CocoPrediction):
            raise TypeError("prediction must be a CocoPrediction instance")
        self.predictions.append(prediction)

    def _copy(self) -> "CocoImage":
        """Return a copy that can be changed without changing this image, faster than a deepcopy."""
        image = copy.copy(self)
        image.annotations = [copy.copy(annotation) for annotation in self.annotations]
        image.predictions = [copy.copy(prediction) for prediction in self.predictions]
        return image

    @property
    def json(self) -> dict:
        """Get image as COCO formatted dictionary."""
        return {
            "id": self.id,
            "file_name": self.file_name,
            "height": self.height,
            "width": self.width,
        }

    def __repr__(self) -> str:
        """Return string representation of the image."""
        return f"""CocoImage<
    id: {self.id},
    file_name: {self.file_name},
    height: {self.height},
    width: {self.width},
    annotations: List[CocoAnnotation],
    predictions: List[CocoPrediction]>"""


class CocoVidImage(CocoImage):
    """COCOVid formatted image.

    https://github.com/open-mmlab/mmtracking/blob/master/docs/tutorials/customize_dataset.md#the-cocovid-annotation-file
    """

    annotations: list[CocoVidAnnotation]  # ty: ignore[incompatible-attribute-override]

    def __init__(
        self,
        file_name: str,
        height: int,
        width: int,
        video_id: int | None = None,
        frame_id: int | None = None,
        id: int | None = None,
    ) -> None:
        """Create CocoVidImage object.

        Args:
            id: int
                Image id
            file_name: str
                Image path
            height: int
                Image height in pixels
            width: int
                Image width in pixels
            frame_id: int
                0-indexed frame id
            video_id: int
                Video id
        """
        super().__init__(file_name=file_name, height=height, width=width, id=id)
        self.frame_id = frame_id
        self.video_id = video_id

    @classmethod
    def from_coco_image(
        cls: type[_TCocoVidImage], coco_image: CocoImage, video_id: int | None = None, frame_id: int | None = None
    ) -> _TCocoVidImage:
        """Create CocoVidImage object using CocoImage object.

        Args:
            coco_image: CocoImage
            frame_id: int
                0-indexed frame id
            video_id: int
                Video id
        """
        return cls(
            file_name=coco_image.file_name,
            height=coco_image.height,
            width=coco_image.width,
            id=coco_image.id,
            video_id=video_id,
            frame_id=frame_id,
        )

    def add_annotation(self, annotation: CocoVidAnnotation) -> None:  # ty: ignore[incompatible-method-override]
        """Add annotation to this CocoImage instance.

        Args:
            annotation: CocoVidAnnotation object to add.
        """
        if not isinstance(annotation, CocoVidAnnotation):
            raise TypeError("annotation must be a CocoVidAnnotation instance")
        self.annotations.append(annotation)

    @property
    def json(self) -> dict:
        """Get image as COCOVid formatted dictionary."""
        return {
            "file_name": self.file_name,
            "height": self.height,
            "width": self.width,
            "id": self.id,
            "video_id": self.video_id,
            "frame_id": self.frame_id,
        }

    def __repr__(self) -> str:
        """Return string representation of the image."""
        return f"""CocoVidImage<
    file_name: {self.file_name},
    height: {self.height},
    width: {self.width},
    id: {self.id},
    video_id: {self.video_id},
    frame_id: {self.frame_id},
    annotations: List[CocoVidAnnotation]>"""


class CocoVideo:
    """COCO formatted video.

    https://github.com/open-mmlab/mmtracking/blob/master/docs/tutorials/customize_dataset.md#the-cocovid-annotation-file
    """

    def __init__(
        self,
        name: str,
        id: int | None = None,
        fps: float | None = None,
        height: int | None = None,
        width: int | None = None,
    ) -> None:
        """Create CocoVideo object.

        Args:
            name: str
                Video name
            id: int
                Video id
            fps: float
                Video fps
            height: int
                Video height in pixels
            width: int
                Video width in pixels
        """
        self.name = name
        self.id = id
        self.fps = fps
        self.height = height
        self.width = width
        self.images: list[CocoVidImage] = []  # list of CocoImage that belong to this video

    def add_image(self, image: CocoImage) -> None:
        """Add image to this CocoVideo instance.

        Args:
            image: CocoImage.
        """
        if not isinstance(image, CocoImage):
            raise TypeError("image must be a CocoImage instance")
        self.images.append(CocoVidImage.from_coco_image(image))

    def add_cocovidimage(self, cocovidimage: CocoVidImage) -> None:
        """Add CocoVidImage to this CocoVideo instance.

        Args:
            cocovidimage: CocoVidImage.
        """
        if not isinstance(cocovidimage, CocoVidImage):
            raise TypeError("cocovidimage must be a CocoVidImage instance")
        self.images.append(cocovidimage)

    @property
    def json(self) -> dict:
        """Get video as COCO formatted dictionary."""
        return {
            "name": self.name,
            "id": self.id,
            "fps": self.fps,
            "height": self.height,
            "width": self.width,
        }

    def __repr__(self) -> str:
        """Return string representation of the video."""
        return f"""CocoVideo<
    id: {self.id},
    name: {self.name},
    fps: {self.fps},
    height: {self.height},
    width: {self.width},
    images: List[CocoVidImage]>"""


class Coco:
    """COCO dataset object for managing images, annotations, and predictions."""

    def __init__(
        self,
        name: str | None = None,
        image_dir: str | None = None,
        remapping_dict: dict[int, int] | None = None,
        ignore_negative_samples: bool = False,
        clip_bboxes_to_img_dims: bool = False,
        image_id_setting: Literal["auto", "manual"] = "auto",
    ) -> None:
        """Create Coco object.

        Args:
            name: Name of the Coco dataset, determines exported json name.
            image_dir: Base file directory that contains dataset images. Required for dataset merging.
            remapping_dict: Maps category ids, e.g., {1:0, 2:1} maps category id 1 to 0.
            ignore_negative_samples: If True, ignores images without annotations.
            clip_bboxes_to_img_dims: If True, clips bounding boxes to image dimensions.
            image_id_setting: How to assign image ids while exporting ("auto" or "manual").
        """
        if image_id_setting not in ["auto", "manual"]:
            raise ValueError("image_id_setting must be either 'auto' or 'manual'")
        self.name: str | None = name
        self.image_dir: str | None = image_dir
        self.remapping_dict: dict[int, int] | None = remapping_dict
        self.ignore_negative_samples = ignore_negative_samples
        self.categories: list[CocoCategory] = []
        self.images: list[CocoImage] = []
        self._stats: dict | None = None
        self.clip_bboxes_to_img_dims = clip_bboxes_to_img_dims
        self.image_id_setting = image_id_setting

    def add_categories_from_coco_category_list(self, coco_category_list: list[dict]) -> None:
        """Create CocoCategory object using coco category list.

        Args:
            coco_category_list: List[Dict]
                [
                    {"supercategory": "person", "id": 1, "name": "person"},
                    {"supercategory": "vehicle", "id": 2, "name": "bicycle"}
                ]
        """
        for coco_category in coco_category_list:
            if self.remapping_dict is not None:
                category_id = self.remapping_dict.get(coco_category["id"], coco_category["id"])
                coco_category = {**coco_category, "id": category_id}

            self.add_category(CocoCategory.from_coco_category(coco_category))

    def add_category(self, category: CocoCategory) -> None:
        """Add category to this Coco instance.

        Args:
            category: CocoCategory
        """
        # assert type(category) == CocoCategory, "category must be a CocoCategory instance"
        if not isinstance(category, CocoCategory):
            raise TypeError("category must be a CocoCategory instance")
        self.categories.append(category)
        self._stats = None  # calculate the stats again when they are needed

    def add_image(self, image: CocoImage) -> None:
        """Add image to this Coco instance.

        Args:
            image: CocoImage
        """
        if self.image_id_setting == "manual" and image.id is None:
            raise ValueError("image id should be manually set for image_id_setting='manual'")
        self.images.append(image)
        self._stats = None  # calculate the stats again when they are needed

    def update_categories(self, desired_name2id: dict[str, int], update_image_filenames: bool = False) -> None:
        """Rearrange category mapping of given COCO object based on given desired_name2id.

        Can also be used to filter some of the categories.

        Args:
            desired_name2id: dict
                {"big_vehicle": 1, "car": 2, "human": 3}
            update_image_filenames: bool
                If True, updates coco image file_names with absolute file paths.
        """
        # init vars
        currentid2desiredid_mapping: dict[int, int | None] = {}
        updated_coco = Coco(
            name=self.name,
            image_dir=self.image_dir,
            remapping_dict=self.remapping_dict,
            ignore_negative_samples=self.ignore_negative_samples,
            clip_bboxes_to_img_dims=self.clip_bboxes_to_img_dims,
            image_id_setting=self.image_id_setting,
        )
        # create category id mapping (currentid2desiredid_mapping)
        for coco_category in self.categories:
            current_category_id = coco_category.id
            current_category_name = coco_category.name
            if not current_category_name:
                logger.warning("no category name provided to update categories")
                continue
            if current_category_name in desired_name2id.keys():
                currentid2desiredid_mapping[current_category_id] = desired_name2id[current_category_name]
            else:
                # ignore categories that are not included in desired_name2id
                currentid2desiredid_mapping[current_category_id] = None

        # add updated categories
        supercategories = _get_supercategories(self.json_categories)
        for name in desired_name2id.keys():
            updated_coco_category = CocoCategory(
                id=desired_name2id[name], name=name, supercategory=supercategories.get(name)
            )
            updated_coco.add_category(updated_coco_category)

        # add updated images & annotations
        for coco_image in self.images:
            updated_coco_image = CocoImage.from_coco_image_dict(coco_image.json)
            # update filename to abspath
            file_name_is_abspath = True if os.path.abspath(coco_image.file_name) == coco_image.file_name else False
            if update_image_filenames and not file_name_is_abspath:
                if not self.image_dir:
                    logger.error("image directory not set")
                else:
                    updated_coco_image.file_name = str(Path(os.path.abspath(self.image_dir)) / coco_image.file_name)
            # update annotations
            for coco_annotation in coco_image.annotations:
                current_category_id = coco_annotation.category_id
                desired_category_id = currentid2desiredid_mapping[current_category_id]
                # append annotations with category id present in desired_name2id
                if desired_category_id is not None:
                    # change a copy, an upsampled dataset holds the same image more than once
                    coco_annotation = copy.copy(coco_annotation)
                    coco_annotation.category_id = desired_category_id
                    # append updated annotation to target coco dict
                    updated_coco_image.add_annotation(coco_annotation)
            # update predictions the same way
            for coco_prediction in coco_image.predictions:
                # a model can predict a category that is not in the dataset, drop those
                desired_category_id = currentid2desiredid_mapping.get(coco_prediction.category_id)
                if desired_category_id is not None:
                    coco_prediction = copy.copy(coco_prediction)
                    coco_prediction.category_id = desired_category_id
                    updated_coco_image.add_prediction(coco_prediction)
            updated_coco.add_image(updated_coco_image)

        # overwrite instance
        self.__dict__ = updated_coco.__dict__

    def merge(self, coco: "Coco", desired_name2id: dict | None = None, verbose: int = 1) -> None:
        """Combine the images/annotations/categories of given coco object with current one.

        Args:
            coco: sahi.utils.coco.Coco instance
                A COCO dataset object
            desired_name2id: dict
                {"human": 1, "car": 2, "big_vehicle": 3}
            verbose: bool
                If True, merging info is printed
        """
        if self.image_dir is None or coco.image_dir is None:
            raise ValueError("image_dir should be provided for merging.")
        if verbose:
            if not desired_name2id:
                print("'desired_name2id' is not specified, combining all categories.")

        # create desired_name2id by combining all categories, if desired_name2id is not specified
        coco1 = self
        # update_categories replaces the attributes, so a shallow copy leaves the caller's object as it is
        coco2 = copy.copy(coco)
        category_ind = 0
        if desired_name2id is None:
            desired_name2id = {}
            for coco in [coco1, coco2]:
                temp_categories = copy.deepcopy(coco.json_categories)
                for temp_category in temp_categories:
                    if temp_category["name"] not in desired_name2id:
                        desired_name2id[temp_category["name"]] = category_ind
                        category_ind += 1
                    else:
                        continue

        supercategories = _get_supercategories(coco1.json_categories + coco2.json_categories)

        # update categories and image paths
        for coco in [coco1, coco2]:
            coco.update_categories(desired_name2id=desired_name2id, update_image_filenames=True)

        # combine images and categories
        coco1.images.extend(coco2.images)
        self.images = coco1.images
        self._make_image_ids_unique()
        self.categories = coco1.categories
        for category in self.categories:
            category.supercategory = supercategories.get(category.name, category.supercategory)

        # print categories
        if verbose:
            print(
                "Categories are formed as:\n",
                self.json_categories,
            )

    @classmethod
    def from_coco_dict_or_path(
        cls: type[_TCoco],
        coco_dict_or_path: dict | str,
        image_dir: str | None = None,
        remapping_dict: dict | None = None,
        ignore_negative_samples: bool = False,
        clip_bboxes_to_img_dims: bool = False,
        use_threads: bool = False,
        num_threads: int = 10,
    ) -> _TCoco:
        """Create coco object from COCO formatted dict or COCO dataset file path.

        Args:
            coco_dict_or_path: dict/str or List[dict/str]
                COCO formatted dict or COCO dataset file path
                List of COCO formatted dict or COCO dataset file path
            image_dir: str
                Base file directory that contains dataset images. Required for merging and yolov5 conversion.
            remapping_dict: dict
                {1:0, 2:1} maps category id 1 to 0 and category id 2 to 1
            ignore_negative_samples: bool
                If True ignores images without annotations in all operations.
            clip_bboxes_to_img_dims: bool = False
                Limits bounding boxes to image dimensions.
            use_threads: bool = False
                Use threads when processing the json image list, defaults to False
            num_threads: int = 10
                Slice the image list to given number of chunks, defaults to 10

        Properties:
            images: list of CocoImage
            category_mapping: dict
        """
        # init coco object
        coco = cls(
            image_dir=image_dir,
            remapping_dict=remapping_dict,
            ignore_negative_samples=ignore_negative_samples,
            clip_bboxes_to_img_dims=clip_bboxes_to_img_dims,
        )

        if type(coco_dict_or_path) not in [str, dict]:
            raise TypeError("coco_dict_or_path should be a dict or str")

        # load coco dict if path is given
        if isinstance(coco_dict_or_path, str):
            coco_dict = cast("dict[Any, Any]", load_json(coco_dict_or_path))
        else:
            coco_dict = coco_dict_or_path

        # arrange image id to annotation id mapping
        coco.add_categories_from_coco_category_list(coco_dict["categories"])
        image_id_to_annotation_list = get_imageid2annotationlist_mapping(coco_dict)
        category_mapping = coco.category_mapping

        # https://github.com/obss/sahi/issues/98
        image_id_set: set = set()
        image_dicts = []
        for coco_image_dict in coco_dict["images"]:
            image_id = coco_image_dict["id"]
            if image_id in image_id_set:
                print(f"duplicate image_id: {image_id}, will be ignored.")
                continue
            image_id_set.add(image_id)
            image_dicts.append(coco_image_dict)

        def load_images(image_list: list[dict], description: str) -> list[CocoImage]:
            coco_images = []
            for coco_image_dict in progress(image_list, description):
                coco_image = CocoImage.from_coco_image_dict(coco_image_dict)
                for annotation_dict in image_id_to_annotation_list[coco_image_dict["id"]]:
                    category_id = annotation_dict["category_id"]
                    if remapping_dict is not None:
                        # an id that is not in remapping_dict stays the same, as it does for the categories
                        category_id = remapping_dict.get(category_id, category_id)
                        annotation_dict = {**annotation_dict, "category_id": category_id}
                    coco_image.add_annotation(
                        CocoAnnotation.from_coco_annotation_dict(
                            category_name=category_mapping[category_id], annotation_dict=annotation_dict
                        )
                    )
                coco_images.append(coco_image)
            return coco_images

        if use_threads is True:
            bounds = pairwise(i * len(image_dicts) // num_threads for i in range(num_threads + 1))
            chunks = [
                (image_dicts[start:finish], f"Loading coco annotations between {start} and {finish}")
                for start, finish in bounds
            ]
            # map keeps the order of the images and raises the errors of the threads
            with ThreadPoolExecutor(num_threads) as pool:
                loaded = list(pool.map(load_images, *zip(*chunks)))
        else:
            loaded = [load_images(image_dicts, "Loading coco annotations")]
        for coco_images in loaded:
            for coco_image in coco_images:
                coco.add_image(coco_image)

        if clip_bboxes_to_img_dims:
            coco = cast(_TCoco, coco.get_coco_with_clipped_bboxes())
        return coco

    @property
    def json_categories(self) -> list[dict]:
        """Get list of categories in JSON format."""
        categories = []
        for category in self.categories:
            categories.append(category.json)
        return categories

    @property
    def category_mapping(self) -> dict[int, str | None]:
        """Get mapping of category IDs to names."""
        category_mapping = {}
        for category in self.categories:
            category_mapping[category.id] = category.name
        return category_mapping

    @property
    def json(self) -> dict:
        """Get COCO formatted dictionary."""
        return create_coco_dict(
            images=self.images,
            categories=self.json_categories,
            ignore_negative_samples=self.ignore_negative_samples,
            image_id_setting=self.image_id_setting,
        )

    @property
    def prediction_array(self) -> list:
        """Get COCO prediction array."""
        return create_coco_prediction_array(
            images=self.images,
            ignore_negative_samples=self.ignore_negative_samples,
            image_id_setting=self.image_id_setting,
        )

    @property
    def stats(self) -> dict:
        """Get dataset statistics."""
        if not self._stats:
            self.calculate_stats()
        return self._stats if self._stats is not None else {}

    def calculate_stats(self) -> None:
        """Calculate dataset statistics, reporting zero for minima without observations."""
        # init all stats
        num_annotations = 0
        num_images = len(self.images)
        num_negative_images = 0
        num_categories = len(self.json_categories)
        category_name_to_zero = {category["name"]: 0 for category in self.json_categories}
        category_name_to_inf = {category["name"]: float("inf") for category in self.json_categories}
        num_images_per_category = copy.deepcopy(category_name_to_zero)
        num_annotations_per_category = copy.deepcopy(category_name_to_zero)
        min_annotation_area_per_category = copy.deepcopy(category_name_to_inf)
        max_annotation_area_per_category = {category["name"]: 0.0 for category in self.json_categories}
        min_num_annotations_in_image = len(self.images[0].annotations) if self.images else 0
        max_num_annotations_in_image = 0
        total_annotation_area = 0.0
        min_annotation_area = float("inf")
        max_annotation_area = 0.0
        for image in self.images:
            image_contains_category = set()
            for annotation in image.annotations:
                annotation_area = annotation.area
                total_annotation_area += annotation_area
                num_annotations_per_category[annotation.category_name] += 1
                image_contains_category.add(annotation.category_name)
                # update min&max annotation area
                if annotation_area > max_annotation_area:
                    max_annotation_area = annotation_area
                if annotation_area < min_annotation_area:
                    min_annotation_area = annotation_area
                if annotation_area > max_annotation_area_per_category[annotation.category_name]:
                    max_annotation_area_per_category[annotation.category_name] = annotation_area
                if annotation_area < min_annotation_area_per_category[annotation.category_name]:
                    min_annotation_area_per_category[annotation.category_name] = annotation_area
            # update num_negative_images
            if len(image.annotations) == 0:
                num_negative_images += 1
            # update num_annotations
            num_annotations += len(image.annotations)
            # update num_images_per_category
            for category_name in image_contains_category:
                num_images_per_category[category_name] += 1
            # update min&max_num_annotations_in_image
            num_annotations_in_image = len(image.annotations)
            if num_annotations_in_image > max_num_annotations_in_image:
                max_num_annotations_in_image = num_annotations_in_image
            if num_annotations_in_image < min_num_annotations_in_image:
                min_num_annotations_in_image = num_annotations_in_image
        if (num_images - num_negative_images) > 0:
            avg_num_annotations_in_image = num_annotations / (num_images - num_negative_images)
            avg_annotation_area = total_annotation_area / num_annotations
        else:
            avg_num_annotations_in_image = 0.0
            avg_annotation_area = 0.0
            min_annotation_area = 0.0
        for category_name, count in num_annotations_per_category.items():
            if not count:
                min_annotation_area_per_category[category_name] = 0.0

        self._stats = {
            "num_images": num_images,
            "num_annotations": num_annotations,
            "num_categories": num_categories,
            "num_negative_images": num_negative_images,
            "num_images_per_category": num_images_per_category,
            "num_annotations_per_category": num_annotations_per_category,
            "min_num_annotations_in_image": min_num_annotations_in_image,
            "max_num_annotations_in_image": max_num_annotations_in_image,
            "avg_num_annotations_in_image": avg_num_annotations_in_image,
            "min_annotation_area": min_annotation_area,
            "max_annotation_area": max_annotation_area,
            "avg_annotation_area": avg_annotation_area,
            "min_annotation_area_per_category": min_annotation_area_per_category,
            "max_annotation_area_per_category": max_annotation_area_per_category,
        }

    def split_coco_as_train_val(self, train_split_rate: float = 0.9, numpy_seed: int = 0) -> dict:
        """Split images into train-val and return as Coco objects.

        Args:
            train_split_rate: float
            numpy_seed: int
                random seed. Actually, this doesn't use numpy, but the random package
                from the standard library, but it is called numpy for compatibility.

        Returns:
            result: Dict with keys "train_coco" and "val_coco".
        """
        # divide images
        num_images = len(self.images)
        shuffled_images = [image._copy() for image in self.images]
        random.seed(numpy_seed)
        random.shuffle(shuffled_images)
        num_train = int(num_images * train_split_rate)
        train_images = shuffled_images[:num_train]
        val_images = shuffled_images[num_train:]

        # form train val coco objects
        train_coco = self._copy_without_images()
        train_coco.name = (self.name or "split") + "_train"
        train_coco.images = train_images

        val_coco = self._copy_without_images()
        val_coco.name = (self.name or "split") + "_val"
        val_coco.images = val_images

        # return result
        return {
            "train_coco": train_coco,
            "val_coco": val_coco,
        }

    def export_as_yolo(
        self,
        output_dir: str | Path,
        train_split_rate: float = 1.0,
        numpy_seed: int = 0,
        mp: bool = False,
        disable_symlink: bool = False,
    ) -> None:
        """Export current COCO dataset in YOLO format.

        Creates train/val folders with image symlinks and txt files and a data yaml file.

        Args:
            output_dir: str
                Export directory.
            train_split_rate: If given 1, exports as train split. If 0, as val split. If between 0-1, exports both.
            numpy_seed: Random seed for splitting.
            mp: If True, multiprocess mode is on (should be in 'if __name__ == "__main__":' block).
            disable_symlink: If True, images will be copied instead of creating symlinks.
        """
        # set split_mode
        if 0 < train_split_rate and train_split_rate < 1:
            split_mode = "TRAINVAL"
        elif train_split_rate == 0:
            split_mode = "VAL"
        elif train_split_rate == 1:
            split_mode = "TRAIN"
        else:
            raise ValueError("train_split_rate cannot be <0 or >1")

        # split dataset
        if split_mode == "TRAINVAL":
            result = self.split_coco_as_train_val(
                train_split_rate=train_split_rate,
                numpy_seed=numpy_seed,
            )
            train_coco = result["train_coco"]
            val_coco = result["val_coco"]
        else:
            train_coco = val_coco = self

        # create train val image dirs
        train_dir: Path | str = ""
        val_dir: Path | str = ""
        if split_mode in ["TRAINVAL", "TRAIN"]:
            train_dir = Path(os.path.abspath(output_dir)) / "train/"
            train_dir.mkdir(parents=True, exist_ok=True)  # create dir
        if split_mode in ["TRAINVAL", "VAL"]:
            val_dir = Path(os.path.abspath(output_dir)) / "val/"
            val_dir.mkdir(parents=True, exist_ok=True)  # create dir

        # create image symlinks and annotation txts
        if split_mode in ["TRAINVAL", "TRAIN"]:
            export_yolo_images_and_txts_from_coco_object(
                output_dir=str(train_dir),
                coco=train_coco,
                ignore_negative_samples=self.ignore_negative_samples,
                mp=mp,
                disable_symlink=disable_symlink,
            )
        if split_mode in ["TRAINVAL", "VAL"]:
            export_yolo_images_and_txts_from_coco_object(
                output_dir=str(val_dir),
                coco=val_coco,
                ignore_negative_samples=self.ignore_negative_samples,
                mp=mp,
                disable_symlink=disable_symlink,
            )

        # create yolov5 data yaml
        data = {
            "train": str(train_dir),
            "val": str(val_dir),
            "nc": len(self.category_mapping),
            "names": list(self.category_mapping.values()),
        }
        save_yaml(data, Path(output_dir) / "data.yml")

    def _copy_without_images(self) -> "Coco":
        """Return a new Coco with the same settings and categories but no images."""
        coco = Coco(
            name=self.name,
            image_dir=self.image_dir,
            remapping_dict=self.remapping_dict,
            ignore_negative_samples=self.ignore_negative_samples,
            clip_bboxes_to_img_dims=self.clip_bboxes_to_img_dims,
            image_id_setting=self.image_id_setting,
        )
        # categories are already remapped, copy them instead of remapping again
        coco.categories = copy.deepcopy(self.categories)
        return coco

    def _make_image_ids_unique(self) -> None:
        """Give images a new id when their manual id is missing or already taken."""
        if self.image_id_setting != "manual":
            return
        used_ids: set[int] = set()
        next_id = max((image.id or 0 for image in self.images), default=0) + 1
        for ind, image in enumerate(self.images):
            if image.id is None or image.id in used_ids:
                # a copy, because an upsampled dataset holds the same image several times
                self.images[ind] = image = copy.copy(image)
                image.id = next_id
                next_id += 1
            used_ids.add(image.id)

    def get_subsampled_coco(self, subsample_ratio: int = 2, category_id: int | None = None) -> "Coco":
        """Subsample images and return as Coco object.

        Args:
            subsample_ratio: int
                10 means take every 10th image with its annotations
            category_id: int
                subsample only images containing given category_id, if -1 then subsamples negative samples
        Returns:
            subsampled_coco: sahi.utils.coco.Coco
        """
        subsampled_coco = self._copy_without_images()

        if category_id is not None:
            # split images by whether they match the given category id
            images_that_contain_category: list[CocoImage] = []
            images_that_doesnt_contain_category: list[CocoImage] = []
            for image in self.images:
                if self._image_matches_category(image, category_id):
                    images_that_contain_category.append(image)
                else:
                    images_that_doesnt_contain_category.append(image)

            selected_images = images_that_contain_category
            # add images that does not contain given category without subsampling
            for image in images_that_doesnt_contain_category:
                subsampled_coco.add_image(image)
        else:
            selected_images = self.images
        for image_ind in range(0, len(selected_images), subsample_ratio):
            subsampled_coco.add_image(selected_images[image_ind])

        return subsampled_coco

    @staticmethod
    def _image_matches_category(image: "CocoImage", category_id: int) -> bool:
        """Return True if the image has an annotation of the category, or no annotations when category_id is -1."""
        if any(annotation.category_id == category_id for annotation in image.annotations):
            return True
        return category_id == -1 and len(image.annotations) == 0

    def get_upsampled_coco(self, upsample_ratio: int = 2, category_id: int | None = None) -> "Coco":
        """Upsample images and return as Coco object.

        Args:
            upsample_ratio: int
                10 means copy each sample 10 times
            category_id: int
                upsample only images containing given category_id, if -1 then upsamples negative samples
        Returns:
            upsampled_coco: sahi.utils.coco.Coco
        """
        upsampled_coco = self._copy_without_images()
        for ind in range(upsample_ratio):
            for image in self.images:
                # the first pass adds every image, later passes add only the matching ones
                if category_id is None or ind == 0 or self._image_matches_category(image, category_id):
                    upsampled_coco.add_image(image)
        upsampled_coco._make_image_ids_unique()

        return upsampled_coco

    def get_area_filtered_coco(
        self, min: int = 0, max_val: float = float("inf"), intervals_per_category: dict | None = None
    ) -> "Coco":
        """Filter annotations by area and return remaining images as Coco object.

        Args:
            min: int
                minimum allowed area
            max_val: int
                maximum allowed area
            intervals_per_category: dict of dicts
                {
                    "human": {"min": 20, "max": 10000},
                    "vehicle": {"min": 50, "max": 15000},
                }

        Returns:
            area_filtered_coco: sahi.utils.coco.Coco
        """
        area_filtered_coco = self._copy_without_images()
        for image in self.images:
            is_valid_image = True
            for annotation in image.annotations:
                if intervals_per_category is not None and annotation.category_name in intervals_per_category.keys():
                    category_based_min = intervals_per_category[annotation.category_name]["min"]
                    category_based_max = intervals_per_category[annotation.category_name]["max"]
                    if annotation.area < category_based_min or annotation.area > category_based_max:
                        is_valid_image = False
                if annotation.area < min or annotation.area > max_val:
                    is_valid_image = False
            if is_valid_image:
                area_filtered_coco.add_image(image)

        return area_filtered_coco

    def get_coco_with_clipped_bboxes(self) -> "Coco":
        """Limits overflowing bounding boxes of annotations and predictions to image dimensions."""
        from sahi.slicing import annotation_inside_slice

        coco = self._copy_without_images()

        for coco_img in self.images:
            img_dims = [0, 0, coco_img.width, coco_img.height]
            coco_image = CocoImage(
                file_name=coco_img.file_name, height=coco_img.height, width=coco_img.width, id=coco_img.id
            )
            for coco_ann in [*coco_img.annotations, *coco_img.predictions]:
                coco_ann_bbox = coco_ann.bbox
                if not coco_ann_bbox or not annotation_inside_slice(
                    annotation={"bbox": coco_ann_bbox}, slice_bbox=img_dims
                ):
                    continue
                sliced_ann = coco_ann.get_sliced_coco_annotation(img_dims)
                bbox = sliced_ann.bbox
                if not bbox:
                    continue
                fields: dict[str, Any] = {
                    "segmentation": sliced_ann.segmentation if coco_ann.segmentation else None,
                    "bbox": bbox,
                    "category_id": coco_ann.category_id,
                    "category_name": coco_ann.category_name,
                    "image_id": coco_ann.image_id,
                    "iscrowd": coco_ann.iscrowd,
                }
                if isinstance(coco_ann, CocoPrediction):
                    coco_image.add_prediction(CocoPrediction(score=coco_ann.score, **fields))
                else:
                    coco_image.add_annotation(CocoAnnotation(**fields))
            coco.add_image(coco_image)
        return coco


def export_yolo_images_and_txts_from_coco_object(
    output_dir: str,
    coco: Coco,
    ignore_negative_samples: bool = False,
    mp: bool = False,
    disable_symlink: bool = False,
    names: list[str | None] | None = None,
) -> None:
    """Create image symlinks and annotation txts in yolo format from coco dataset.

    Args:
        output_dir: str
            Export directory.
        coco: sahi.utils.coco.Coco
            Initialized Coco object that contains images and categories.
        ignore_negative_samples: bool
            If True ignores images without annotations in all operations.
        mp: bool
            If True, multiprocess mode is on.
            Should be called in 'if __name__ == __main__:' block.
        disable_symlink: bool
            If True, symlinks are not created. Instead images are copied.
        names: list[str | None] | None
            The `names` list of the data yaml, when it was not made from the categories of `coco`.
    """
    logger.info("generating image symlinks and annotation files for yolo...")
    # symlink is not supported in colab
    if is_colab() and not disable_symlink:
        logger.warning("symlink is not supported in colab, disabling it...")
        disable_symlink = True
    image_dir = coco.image_dir or ""
    # yolo class ids are the positions of the categories in the data yaml `names` list
    if names is None:
        category_id_to_yolo_id = {category_id: ind for ind, category_id in enumerate(coco.category_mapping)}
    else:
        category_id_to_yolo_id = {category_id: names.index(name) for category_id, name in coco.category_mapping.items()}
    if mp:
        with Pool() as pool:
            args = [
                (coco_image, image_dir, output_dir, ignore_negative_samples, disable_symlink, category_id_to_yolo_id)
                for coco_image in coco.images
            ]
            pool.starmap(
                export_single_yolo_image_and_corresponding_txt,
                progress(args, "Exporting yolo files"),
            )
    else:
        for coco_image in progress(coco.images, "Exporting yolo files"):
            export_single_yolo_image_and_corresponding_txt(
                coco_image, image_dir, output_dir, ignore_negative_samples, disable_symlink, category_id_to_yolo_id
            )


def export_single_yolo_image_and_corresponding_txt(
    coco_image: CocoImage,
    coco_image_dir: str,
    output_dir: str,
    ignore_negative_samples: bool = False,
    disable_symlink: bool = False,
    category_id_to_yolo_id: dict[int, int] | None = None,
) -> None:
    """Generate YOLO formatted image symlink and annotation txt file.

    Args:
        coco_image: CocoImage object.
        coco_image_dir: Image directory path.
        output_dir: Export directory.
        ignore_negative_samples: If True, ignores images without annotations.
        disable_symlink: If True, copies images instead of creating symlinks.
        category_id_to_yolo_id: Maps each COCO category id to its YOLO class id. If None, category ids are
            written unchanged.
    """
    # leave out broken boxes, and skip the image when it has nothing else
    annotations = [annotation for annotation in coco_image.annotations if len(annotation.bbox) == 4]
    if coco_image.annotations and not annotations:
        return
    # YOLO labels cannot mark a crowd, it would be learned as one large object
    annotations = [annotation for annotation in annotations if not annotation.iscrowd]
    # skip images without annotations
    if len(annotations) == 0 and ignore_negative_samples:
        return
    # skip images without suffix
    # https://github.com/obss/sahi/issues/114
    if Path(coco_image.file_name).suffix == "":
        print(f"image file has no suffix, skipping it: '{coco_image.file_name}'")
        return
    elif Path(coco_image.file_name).suffix in [".txt"]:  # TODO: extend this list
        print(f"image file has incorrect suffix, skipping it: '{coco_image.file_name}'")
        return
    # set coco and yolo image paths
    coco_image_path = os.path.abspath(os.path.join(coco_image_dir or "", coco_image.file_name))
    # the file name can also be a path from the working directory
    if not os.path.isfile(coco_image_path) and os.path.isfile(coco_image.file_name):
        coco_image_path = os.path.abspath(coco_image.file_name)
    elif coco_image_dir is None and not os.path.isfile(coco_image_path):
        raise ValueError("You have to specify image_dir of Coco object for yolo conversion.")

    # increment target file name if the image or its label file is already present,
    # images that differ only in their suffix would write to the same label file
    image_name = Path(coco_image.file_name)
    name_increment = 1
    while True:
        filename = image_name.stem if name_increment == 1 else f"{image_name.stem}_{name_increment}"
        yolo_image_path = str(Path(output_dir) / (filename + image_name.suffix))
        yolo_annotation_path = Path(yolo_image_path).with_suffix(".txt")
        name_increment += 1
        if os.path.lexists(yolo_image_path):
            continue
        try:
            # "x" fails if the file exists, so two processes can't take the same name
            open(yolo_annotation_path, "x").close()
            break
        except FileExistsError:
            continue
    # create a symbolic link pointing to coco_image_path named yolo_image_path
    import shutil

    if disable_symlink:
        shutil.copy(coco_image_path, yolo_image_path)
    else:
        try:
            os.symlink(coco_image_path, yolo_image_path)
        except OSError:
            # creating symlinks needs a privilege most Windows accounts don't have
            warnings.warn("symlinks can't be created here, copying images instead", stacklevel=2)
            shutil.copy(coco_image_path, yolo_image_path)
    # calculate annotation normalization ratios
    width = coco_image.width
    height = coco_image.height
    dw = 1.0 / (width)
    dh = 1.0 / (height)
    # create annotation file
    with open(yolo_annotation_path, "w") as outfile:
        for annotation in annotations:
            # convert coco bbox to yolo bbox
            xmin, ymin, bbox_width, bbox_height = annotation.bbox
            x_center = xmin + bbox_width / 2.0
            y_center = ymin + bbox_height / 2.0
            x_center = x_center * dw
            y_center = y_center * dh
            bbox_width = bbox_width * dw
            bbox_height = bbox_height * dh
            category_id = annotation.category_id
            if category_id_to_yolo_id is not None:
                category_id = category_id_to_yolo_id[category_id]
            yolo_bbox = (x_center, y_center, bbox_width, bbox_height)
            # save yolo annotation
            outfile.write(str(category_id) + " " + " ".join([str(value) for value in yolo_bbox]) + "\n")


def _get_supercategories(categories: list[dict]) -> dict[str | None, str]:
    """Return the supercategory of each category name, without categories that are their own supercategory."""
    supercategories: dict[str | None, str] = {}
    for category in categories:
        supercategory = category.get("supercategory")
        if supercategory and supercategory != category["name"]:
            supercategories.setdefault(category["name"], supercategory)
    return supercategories


def update_categories(desired_name2id: dict, coco_dict: dict) -> dict:
    """Rearrange category mapping of COCO dictionary.

    Can also be used to filter some of the categories.

    Args:
        desired_name2id: Desired category name to id mapping,
            e.g. {"big_vehicle": 1, "car": 2, "human": 3}.
        coco_dict: COCO formatted dictionary.

    Returns:
        coco_target: COCO dict with updated/filtered categories.
    """
    # so that original variable doesn't get affected
    coco_source = copy.deepcopy(coco_dict)

    # init target coco dict
    coco_target: dict = {"images": [], "annotations": [], "categories": []}

    # init vars
    currentid2desiredid_mapping: dict = {}
    # create category id mapping (currentid2desiredid_mapping)
    for category in coco_source["categories"]:
        current_category_id = category["id"]
        current_category_name = category["name"]
        if current_category_name in desired_name2id.keys():
            currentid2desiredid_mapping[current_category_id] = desired_name2id[current_category_name]
        else:
            # ignore categories that are not included in desired_name2id
            currentid2desiredid_mapping[current_category_id] = -1

    # update annotations
    for annotation in coco_source["annotations"]:
        current_category_id = annotation["category_id"]
        desired_category_id = currentid2desiredid_mapping[current_category_id]
        # append annotations with category id present in desired_name2id
        if desired_category_id != -1:
            # update cetegory id
            annotation["category_id"] = desired_category_id
            # append updated annotation to target coco dict
            coco_target["annotations"].append(annotation)

    # create desired categories
    supercategories = _get_supercategories(coco_source["categories"])
    categories = []
    for name in desired_name2id.keys():
        category = {}
        category["name"] = name
        category["supercategory"] = supercategories.get(name, name)
        category["id"] = desired_name2id[name]
        categories.append(category)

    # update categories
    coco_target["categories"] = categories

    # update images
    coco_target["images"] = coco_source["images"]

    return coco_target


def update_categories_from_file(desired_name2id: dict, coco_path: str, save_path: str) -> None:
    """Rearrange category mapping from COCO file.

    Can also be used to filter some of the categories.

    Args:
        desired_name2id: Category name to id mapping, e.g., {"human": 1, "car": 2}.
        coco_path: Path to COCO JSON file.
        save_path: Path where the updated COCO JSON will be saved.
    """
    # load source coco dict
    coco_source = cast("dict[Any, Any]", load_json(coco_path))

    # update categories
    coco_target = update_categories(desired_name2id, coco_source)

    # save modified coco file
    save_json(coco_target, save_path)


def merge(coco_dict1: dict, coco_dict2: dict, desired_name2id: dict | None = None) -> dict:
    """Combine 2 coco formatted annotations dicts, and returns the combined coco dict.

    Args:
        coco_dict1: dict
            First coco dictionary.
        coco_dict2: dict
            Second coco dictionary.
        desired_name2id: dict
            {"human": 1, "car": 2, "big_vehicle": 3}
            Without it, the categories of both dicts are kept.

    Returns:
        merged_coco_dict: Merged COCO dict.
    """
    # copy input dicts so that original dicts are not affected
    temp_coco_dict1 = copy.deepcopy(coco_dict1)
    temp_coco_dict2 = copy.deepcopy(coco_dict2)

    # rearrange categories if any desired_name2id mapping is given
    if desired_name2id is not None:
        temp_coco_dict1 = update_categories(desired_name2id, temp_coco_dict1)
        temp_coco_dict2 = update_categories(desired_name2id, temp_coco_dict2)

    # rearrange categories of the second coco based on first, if their categories are not the same
    if temp_coco_dict1["categories"] != temp_coco_dict2["categories"]:
        desired_name2id = {category["name"]: category["id"] for category in temp_coco_dict1["categories"]}
        # a category that only the second coco has gets the next free id
        next_category_id = max(desired_name2id.values(), default=-1) + 1
        for category in temp_coco_dict2["categories"]:
            if category["name"] not in desired_name2id:
                desired_name2id[category["name"]] = next_category_id
                temp_coco_dict1["categories"].append({**category, "id": next_category_id})
                next_category_id += 1
        temp_coco_dict2 = update_categories(desired_name2id, temp_coco_dict2)

    # calculate first image and annotation index of the second coco file
    # the first coco may have no images or no annotations to continue the ids from
    max_image_id = max((image["id"] for image in coco_dict1["images"]), default=0)
    max_annotation_id = max((annotation["id"] for annotation in coco_dict1["annotations"]), default=0)

    merged_coco_dict = temp_coco_dict1

    for image in temp_coco_dict2["images"]:
        image["id"] += max_image_id + 1
        merged_coco_dict["images"].append(image)

    for annotation in temp_coco_dict2["annotations"]:
        annotation["image_id"] += max_image_id + 1
        annotation["id"] += max_annotation_id + 1
        merged_coco_dict["annotations"].append(annotation)

    supercategories = _get_supercategories(coco_dict1["categories"] + coco_dict2["categories"])
    for category in merged_coco_dict["categories"]:
        if category["name"] in supercategories:
            category["supercategory"] = supercategories[category["name"]]

    return merged_coco_dict


def merge_from_list(coco_dict_list: list[dict], desired_name2id: dict | None = None, verbose: int = 1) -> dict:
    """Combine a list of coco formatted annotations dicts, and returns the combined coco dict.

    Args:
        coco_dict_list: list of dict
            A list of coco dicts
        desired_name2id: dict
            {"human": 1, "car": 2, "big_vehicle": 3}
        verbose: bool
            If True, merging info is printed
    Returns:

        merged_coco_dict: dict
            Merged COCO dict.
    """
    if verbose:
        if not desired_name2id:
            print("'desired_name2id' is not specified, combining all categories.")

    # create desired_name2id by combinin all categories, if desired_name2id is not specified
    if desired_name2id is None:
        desired_name2id = {}
        ind = 0
        for coco_dict in coco_dict_list:
            temp_categories = copy.deepcopy(coco_dict["categories"])
            for temp_category in temp_categories:
                if temp_category["name"] not in desired_name2id:
                    desired_name2id[temp_category["name"]] = ind
                    ind += 1
                else:
                    continue

    merged_coco_dict = update_categories(desired_name2id, coco_dict_list[0])
    for coco_dict in coco_dict_list[1:]:
        merged_coco_dict = merge(merged_coco_dict, coco_dict, desired_name2id)

    # print categories
    if verbose:
        print(
            "Categories are formed as:\n",
            merged_coco_dict["categories"],
        )

    return merged_coco_dict


def merge_from_file(coco_path1: str, coco_path2: str, save_path: str) -> None:
    """Combine 2 coco formatted annotations files given their paths, and saves the combined file to save_path.

    Args:
        coco_path1: Path for the first coco file.
        coco_path2: Path for the second coco file.
        save_path: Path to save the merged file, e.g. "dirname/coco.json".
    """
    # load coco files to be combined
    coco_dict1 = cast("dict[Any, Any]", load_json(coco_path1))
    coco_dict2 = cast("dict[Any, Any]", load_json(coco_path2))

    # merge coco dicts
    merged_coco_dict = merge(coco_dict1, coco_dict2)

    # save merged coco dict
    save_json(merged_coco_dict, save_path)


def get_imageid2annotationlist_mapping(coco_dict: dict) -> dict[int, list[dict]]:
    """Get image_id to annotationlist mapping for faster indexing.

    Args:
        coco_dict: COCO dict with fields "images", "annotations", "categories".

    Returns:
        image_id_to_annotation_list: Mapping from image id to list of annotation dicts.
    """
    image_id_to_annotation_list: dict = defaultdict(list)
    logger.debug("indexing coco dataset annotations...")
    # the files of the COCO test sets have no annotations
    for annotation in coco_dict.get("annotations", []):
        image_id = annotation["image_id"]
        image_id_to_annotation_list[image_id].append(annotation)

    return image_id_to_annotation_list


def create_coco_dict(
    images: list[CocoImage],
    categories: list[dict],
    ignore_negative_samples: bool = False,
    image_id_setting: str = "auto",
) -> dict:
    """Create COCO dict with fields "images", "annotations", "categories".

    Args:
        images: List of CocoImage containing a list of CocoAnnotation.
        categories: List of Dict
            COCO categories.
        ignore_negative_samples: If True, images without annotations are ignored.
        image_id_setting: How to assign image ids while exporting can be
            auto --> will assign id from scratch (<CocoImage>.id will be ignored)
            manual --> you will need to provide image ids in <CocoImage> instances (<CocoImage>.id can not be None)

    Returns:
        coco_dict: COCO dict with fields "images", "annotations", "categories".
    """
    # assertion of parameters
    if image_id_setting not in ["auto", "manual"]:
        raise ValueError("'image_id_setting' should be one of ['auto', 'manual']")

    # define accumulators
    image_index = 1
    annotation_id = 1
    coco_dict = dict(images=[], annotations=[], categories=categories)
    exported_images = []
    for coco_image in images:
        # get coco annotations
        coco_annotations = coco_image.annotations
        # get num annotations
        num_annotations = len(coco_annotations)
        # if ignore_negative_samples is True and no annotations, skip image
        if ignore_negative_samples and num_annotations == 0:
            continue
        else:
            # get image_id
            if image_id_setting == "auto":
                image_id = image_index
                image_index += 1
            elif image_id_setting == "manual":
                if coco_image.id is None:
                    raise ValueError("'coco_image.id' should be set manually when image_id_setting == 'manual'")
                image_id = coco_image.id

            # create coco image object
            out_image = {
                "height": coco_image.height,
                "width": coco_image.width,
                "id": image_id,
                "file_name": coco_image.file_name,
            }
            coco_dict["images"].append(out_image)
            exported_images.append((image_id, coco_annotations))

    measure_areas([annotation for _, coco_annotations in exported_images for annotation in coco_annotations])

    # do the same for image annotations
    for image_id, coco_annotations in exported_images:
        for coco_annotation in coco_annotations:
            # create coco annotation object
            out_annotation = {
                "iscrowd": coco_annotation.iscrowd,
                "image_id": image_id,
                "bbox": coco_annotation.bbox,
                "segmentation": coco_annotation.segmentation,
                "category_id": coco_annotation.category_id,
                "id": annotation_id,
                "area": coco_annotation.area,
            }
            coco_dict["annotations"].append(out_annotation)
            # increment annotation id
            annotation_id += 1

    # return coco dict
    return coco_dict


def create_coco_prediction_array(
    images: list[CocoImage], ignore_negative_samples: bool = False, image_id_setting: str = "auto"
) -> list[dict]:
    """Create COCO prediction array which is list of predictions.

    Args:
        images: List of CocoImage containing a list of CocoAnnotation.
        ignore_negative_samples: If True, images without annotations are ignored, as in create_coco_dict.
        image_id_setting: How to assign image ids while exporting can be
            auto --> will assign id from scratch (<CocoImage>.id will be ignored)
            manual --> you will need to provide image ids in <CocoImage> instances (<CocoImage>.id can not be None)

    Returns:
        coco_prediction_array: COCO predictions array.
    """
    # assertion of parameters
    if image_id_setting not in ["auto", "manual"]:
        raise ValueError("'image_id_setting' should be one of ['auto', 'manual']")
    # define accumulators
    image_index = 1
    prediction_id = 1
    predictions_array = []
    for coco_image in images:
        # get coco predictions
        coco_predictions = coco_image.predictions
        # skip the images that create_coco_dict skips, otherwise the image ids of the two exports don't match
        if ignore_negative_samples and len(coco_image.annotations) == 0:
            continue
        else:
            # get image_id
            if image_id_setting == "auto":
                image_id = image_index
                image_index += 1
            elif image_id_setting == "manual":
                if coco_image.id is None:
                    raise ValueError("'coco_image.id' should be set manually when image_id_setting == 'manual'")
                image_id = coco_image.id

            # create coco prediction object
            for prediction_index, coco_prediction in enumerate(coco_predictions):
                # create coco prediction object
                out_prediction = {
                    "id": prediction_id,
                    "image_id": image_id,
                    "bbox": coco_prediction.bbox,
                    "score": coco_prediction.score,
                    "category_id": coco_prediction.category_id,
                    "segmentation": coco_prediction.segmentation,
                    "iscrowd": coco_prediction.iscrowd,
                    "area": coco_prediction.area,
                }
                predictions_array.append(out_prediction)

                # increment prediction id
                prediction_id += 1

    # return predictions array
    return predictions_array


def add_bbox_and_area_to_coco(
    source_coco_path: str = "",
    target_coco_path: str = "",
    add_bbox: bool = True,
    add_area: bool = True,
) -> dict:
    """Calculate and fill bbox and area fields in COCO annotations.

    Takes a COCO dataset file, calculates bbox and area fields, and exports updated dict.

    Returns:
        coco_dict: Updated COCO dict.
    """
    coco_dict = cast("dict[Any, Any]", load_json(source_coco_path))
    annotations = coco_dict["annotations"]
    segmentations = [_get_polygon_segmentation(annotation) for annotation in annotations]
    # measuring all of them together is much faster than one at a time
    areas = polygon_areas([clean_polygons(segmentation) for segmentation in segmentations]).tolist()
    for annotation, segmentation, area in zip(annotations, segmentations, areas):
        # an annotation without a mask keeps the box and area it has
        if not any(segmentation):
            continue
        if add_bbox:
            xs = [x for polygon in segmentation for x in polygon[0::2]]
            ys = [y for polygon in segmentation for y in polygon[1::2]]
            annotation["bbox"] = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
        if add_area:
            annotation["area"] = area

    save_json(coco_dict, target_coco_path)
    return coco_dict


@dataclass
class DatasetClassCounts:
    """Stores the number of images that include each category in a dataset."""

    counts: dict
    total_images: int

    def frequencies(self) -> dict:
        """Calculate the frequency of images that contain each category."""
        return {cid: count / self.total_images for cid, count in self.counts.items()}

    def __add__(self, o: "DatasetClassCounts") -> "DatasetClassCounts":
        """Add two DatasetClassCounts objects together."""
        total = self.total_images + o.total_images
        exclusive_keys = set(o.counts.keys()) - set(self.counts.keys())
        counts = {}
        for k, v in self.counts.items():
            counts[k] = v + o.counts.get(k, 0)
        for k in exclusive_keys:
            counts[k] = o.counts[k]
        return DatasetClassCounts(counts, total)


def count_images_with_category(coco_file_path: str) -> DatasetClassCounts:
    """Count images with each category in COCO dataset.

    Args:
        coco_file_path: Path to COCO dataset file.

    Returns:
        DatasetClassCounts object storing counts.
    """
    image_id_2_category_2_count: defaultdict[Any, defaultdict[Any, int]] = defaultdict(lambda: defaultdict(int))
    coco = cast("dict[Any, Any]", load_json(coco_file_path))
    for annotation in coco["annotations"]:
        image_id = annotation["image_id"]
        cid = annotation["category_id"]
        image_id_2_category_2_count[image_id][cid] = image_id_2_category_2_count[image_id][cid] + 1

    category_2_count_defaultdict: defaultdict[Any, int] = defaultdict(int)
    for image_id, image_category_2_count in image_id_2_category_2_count.items():
        for cid, count in image_category_2_count.items():
            if count > 0:
                category_2_count_defaultdict[cid] = category_2_count_defaultdict[cid] + 1

    category_2_count: dict[Any, int] = dict(category_2_count_defaultdict)
    total_images = len(coco["images"])
    return DatasetClassCounts(category_2_count, total_images)


class CocoVid:
    """COCOVid dataset object for managing videos, images, and annotations."""

    def __init__(self, name: str | None = None, remapping_dict: dict | None = None) -> None:
        """Initialize a COCOVid dataset object.

        Args:
            name: Name of the CocoVid dataset, determines exported json name.
            remapping_dict: Category id mapping, e.g., {1:0, 2:1} maps id 1 to 0.
        """
        self.name = name
        self.remapping_dict = remapping_dict
        self.categories: list[CocoCategory] = []
        self.videos: list[CocoVideo] = []

    def add_categories_from_coco_category_list(self, coco_category_list: list[dict]) -> None:
        """Create CocoCategory object using coco category list.

        Args:
            coco_category_list: List[Dict]
                [
                    {"supercategory": "person", "id": 1, "name": "person"},
                    {"supercategory": "vehicle", "id": 2, "name": "bicycle"}
                ]
        """
        for coco_category in coco_category_list:
            if self.remapping_dict is not None:
                category_id = self.remapping_dict.get(coco_category["id"], coco_category["id"])
                coco_category = {**coco_category, "id": category_id}

            self.add_category(CocoCategory.from_coco_category(coco_category))

    def add_category(self, category: CocoCategory) -> None:
        """Add category to this CocoVid instance.

        Args:
            category: CocoCategory
        """
        if not isinstance(category, CocoCategory):
            raise TypeError("category must be a CocoCategory instance")
        self.categories.append(category)

    @property
    def json_categories(self) -> list[dict]:
        """Get list of categories in JSON format."""
        categories = []
        for category in self.categories:
            categories.append(category.json)
        return categories

    @property
    def category_mapping(self) -> dict[int, str | None]:
        """Get mapping of category IDs to names."""
        category_mapping = {}
        for category in self.categories:
            category_mapping[category.id] = category.name
        return category_mapping

    def add_video(self, video: CocoVideo) -> None:
        """Add video to this CocoVid instance.

        Args:
            video: CocoVideo
        """
        if not isinstance(video, CocoVideo):
            raise TypeError("video must be a CocoVideo instance")
        self.videos.append(video)

    @property
    def json(self) -> dict:
        """Get COCO formatted dictionary.

        Instance ids are renumbered from 1 across all videos.
        """
        coco_dict = {
            "videos": [],
            "images": [],
            "annotations": [],
            "categories": self.json_categories,
        }
        annotation_id = 1
        image_id = 1
        video_id = 1
        global_instance_id = 1
        for coco_video in self.videos:
            coco_video.id = video_id
            coco_dict["videos"].append(coco_video.json)

            frame_id = 0
            # instance ids are unique within their video only, number them over the whole dataset
            instance_ids = sorted(
                {
                    annotation.instance_id
                    for image in coco_video.images
                    for annotation in image.annotations
                    if annotation.instance_id is not None
                }
            )
            instance_id_to_global_id = {
                instance_id: global_instance_id + ind for ind, instance_id in enumerate(instance_ids)
            }
            global_instance_id += len(instance_ids)
            for cocovid_image in coco_video.images:
                cocovid_image.id = image_id
                cocovid_image.frame_id = frame_id
                cocovid_image.video_id = coco_video.id
                coco_dict["images"].append(cocovid_image.json)

                for cocovid_annotation in cocovid_image.annotations:
                    cocovid_annotation.id = annotation_id
                    cocovid_annotation.image_id = cocovid_image.id
                    annotation_json = cocovid_annotation.json

                    instance_id = cocovid_annotation.instance_id
                    if instance_id is not None:
                        annotation_json["instance_id"] = instance_id_to_global_id[instance_id]
                    coco_dict["annotations"].append(annotation_json)

                    # increment annotation_id
                    annotation_id = copy.deepcopy(annotation_id + 1)
                # increment image_id and frame_id
                image_id = copy.deepcopy(image_id + 1)
                frame_id = copy.deepcopy(frame_id + 1)
            # increment video_id
            video_id = copy.deepcopy(video_id + 1)

        return coco_dict


def remove_invalid_coco_results(
    result_list_or_path: list | str, dataset_dict_or_path: dict | str | None = None
) -> list[dict]:
    """Remove invalid predictions from coco result.

    Removes predictions with negative bbox values or extreme bbox values.

    Args:
        result_list_or_path: path or list for coco result json
        dataset_dict_or_path (optional): path or dict for coco dataset json
    """
    # prepare coco results
    if isinstance(result_list_or_path, str):
        result_list = cast("list[dict]", load_json(result_list_or_path))
    elif isinstance(result_list_or_path, list):
        result_list = result_list_or_path
    else:
        raise TypeError('incorrect type for "result_list_or_path"')

    # prepare image info from coco dataset
    if dataset_dict_or_path is not None:
        if isinstance(dataset_dict_or_path, str):
            dataset_dict = cast("dict[Any, Any]", load_json(dataset_dict_or_path))
        elif isinstance(dataset_dict_or_path, dict):
            dataset_dict = dataset_dict_or_path
        else:
            raise TypeError('incorrect type for "dataset_dict"')
        image_id_to_height: dict[Any, Any] = {}
        image_id_to_width: dict[Any, Any] = {}
        for coco_image in dataset_dict["images"]:
            image_id_to_height[coco_image["id"]] = coco_image["height"]
            image_id_to_width[coco_image["id"]] = coco_image["width"]

    # remove invalid predictions
    fixed_result_list = []
    for coco_result in result_list:
        bbox = coco_result["bbox"]
        # ignore invalid predictions
        if not bbox or len(bbox) != 4 or min(bbox) < 0:
            print(f"ignoring invalid prediction with bbox: {bbox}")
            continue
        if dataset_dict_or_path is not None:
            if (
                bbox[1] > image_id_to_height[coco_result["image_id"]]
                or bbox[3] > image_id_to_height[coco_result["image_id"]]
                or bbox[0] > image_id_to_width[coco_result["image_id"]]
                or bbox[2] > image_id_to_width[coco_result["image_id"]]
            ):
                print(f"ignoring invalid prediction with bbox: {bbox}")
                continue
        fixed_result_list.append(coco_result)
    return fixed_result_list


def export_coco_as_yolo(
    output_dir: str,
    train_coco: Coco | None = None,
    val_coco: Coco | None = None,
    train_split_rate: float = 0.9,
    numpy_seed: int = 0,
    disable_symlink: bool = False,
) -> str:
    """Export current COCO dataset in ultralytics/YOLO format.

    Creates train val folders with image symlinks and txt files and a data yaml file.
    The `names` list in data.yml comes from `train_coco`, and categories found only in
    `val_coco` are appended to it with a warning.

    Args:
        output_dir: str
            Export directory.
        train_coco: Coco
            coco object for training
        val_coco: Coco
            coco object for val
        train_split_rate: float
            train split rate between 0 and 1. will be used when val_coco is None.
        numpy_seed: int
            To fix the numpy seed.
        disable_symlink: bool
            If True, copy images instead of creating symlinks.

    Returns:
        yaml_path: str
            Path for the exported YOLO data.yml
    """
    # set split_mode
    if train_coco and not val_coco:
        split_mode = True
    elif train_coco and val_coco:
        split_mode = False
    else:
        raise ValueError("'train_coco' have to be provided")

    # check train_split_rate
    if split_mode and not (0 < train_split_rate < 1):
        raise ValueError("train_split_rate cannot be <0 or >1")

    # split dataset
    if split_mode:
        result = train_coco.split_coco_as_train_val(
            train_split_rate=train_split_rate,
            numpy_seed=numpy_seed,
        )
        train_coco = result["train_coco"]
        val_coco = result["val_coco"]

    # create train val image dirs
    train_dir = Path(os.path.abspath(output_dir)) / "train/"
    train_dir.mkdir(parents=True, exist_ok=True)  # create dir
    val_dir = Path(os.path.abspath(output_dir)) / "val/"
    val_dir.mkdir(parents=True, exist_ok=True)  # create dir

    assert val_coco, "Validation Coco object not set"
    # both splits share one data yaml, but their category lists can differ in order or length
    names = list(train_coco.category_mapping.values())
    val_only_names = [name for name in val_coco.category_mapping.values() if name not in names]
    if val_only_names:
        logger.warning(f"categories that are only in val_coco are added to the data yaml: {val_only_names}")
        names += val_only_names

    # create image symlinks and annotation txts
    export_yolo_images_and_txts_from_coco_object(
        output_dir=str(train_dir),
        coco=train_coco,
        ignore_negative_samples=train_coco.ignore_negative_samples,
        mp=False,
        disable_symlink=disable_symlink,
        names=names,
    )
    export_yolo_images_and_txts_from_coco_object(
        output_dir=str(val_dir),
        coco=val_coco,
        ignore_negative_samples=val_coco.ignore_negative_samples,
        mp=False,
        disable_symlink=disable_symlink,
        names=names,
    )

    # create yolov5 data yaml
    data = {
        "train": str(train_dir).replace("\\", "/"),
        "val": str(val_dir).replace("\\", "/"),
        "nc": len(names),
        "names": names,
    }
    yaml_path = str(Path(output_dir) / "data.yml")
    save_yaml(data, yaml_path)
    return yaml_path


def export_coco_as_yolo_via_yml(
    yml_path: str, output_dir: str, train_split_rate: float = 0.9, numpy_seed: int = 0, disable_symlink: bool = False
) -> str:
    """Export current COCO dataset in ultralytics/YOLO format using a YML file.

    Creates train val folders with image symlinks and txt files and a data yaml file.

    Args:
        yml_path: str
            file should contain these fields:
                train_json_path: str
                train_image_dir: str
                val_json_path: str
                val_image_dir: str
        output_dir: str
            Export directory.
        train_split_rate: float
            train split rate between 0 and 1. will be used when val_json_path is None.
        numpy_seed: int
            To fix the numpy seed.
        disable_symlink: bool
            If True, copy images instead of creating symlinks.

    Returns:
        yaml_path: str
            Path for the exported YOLO data.yml
    """
    config_dict = load_yaml(yml_path)

    if config_dict["train_json_path"]:
        if not config_dict["train_image_dir"]:
            raise ValueError(f"{yml_path} is missing `train_image_dir`")
        train_coco = Coco.from_coco_dict_or_path(
            config_dict["train_json_path"], image_dir=config_dict["train_image_dir"]
        )
    else:
        train_coco = None

    if config_dict["val_json_path"]:
        if not config_dict["val_image_dir"]:
            raise ValueError(f"{yml_path} is missing `val_image_dir`")
        val_coco = Coco.from_coco_dict_or_path(config_dict["val_json_path"], image_dir=config_dict["val_image_dir"])
    else:
        val_coco = None

    yaml_path = export_coco_as_yolo(
        output_dir=output_dir,
        train_coco=train_coco,
        val_coco=val_coco,
        train_split_rate=train_split_rate,
        numpy_seed=numpy_seed,
        disable_symlink=disable_symlink,
    )

    return yaml_path
