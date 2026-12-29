"""Tests for BoundingBox, Category, Mask, ObjectAnnotation and ObjectPrediction."""

import dataclasses
import importlib.util
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import sahi
from sahi.annotation import BoundingBox, Category, Mask, ObjectAnnotation
from sahi.prediction import ObjectPrediction

# a 4 by 3 rectangle at (2, 1) in a 10 by 12 image
SEGMENTATION = [[2.0, 1.0, 6.0, 1.0, 6.0, 4.0, 2.0, 4.0]]
FULL_SHAPE = [10, 12]


def test_top_level_exports() -> None:
    """The lazy names on the sahi package resolve to the real classes."""
    assert sahi.BoundingBox is BoundingBox
    assert sahi.Category is Category
    assert sahi.Mask is Mask
    assert sahi.ObjectPrediction is ObjectPrediction
    for name in sahi.__all__:
        assert getattr(sahi, name) is not None
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        _ = sahi.missing

    detection_model = sahi.DetectionModel(model_path="model_path", image_size=640, load_at_init=False)
    assert (detection_model.model_path, detection_model.image_size) == ("model_path", 640)


def test_bounding_box() -> None:
    """Conversions, expansion and shifting of a box."""
    bbox = BoundingBox([30.0, 30.0, 100.0, 150.0])
    expanded_bbox = bbox.get_expanded_box(ratio=0.1)
    assert expanded_bbox.to_xywh() == [23.0, 18.0, 84.0, 144.0]
    assert expanded_bbox.to_xyxy() == [23.0, 18.0, 107.0, 162.0]
    assert bbox.to_coco_bbox() == bbox.to_xywh() == [30.0, 30.0, 70.0, 120.0]
    assert bbox.to_voc_bbox() == bbox.to_xyxy()
    assert bbox.area == 70 * 120
    assert repr(bbox) == "BoundingBox: <(30.0, 30.0, 100.0, 150.0), w: 70.0, h: 120.0>"

    shifted = BoundingBox([30.0, 30.0, 100.0, 150.0], shift_amount=(50, 40))
    assert (shifted.shift_x, shifted.shift_y) == (50, 40)
    assert shifted.get_shifted_box().to_xyxy() == [80.0, 70.0, 150.0, 190.0]

    # expand and clip in slice coordinates before shifting to the full image
    bbox = BoundingBox((2, 10, 42, 30), shift_amount=(100, 200))
    assert bbox.get_expanded_box(ratio=0).to_shifted_xyxy() == bbox.to_shifted_xyxy()
    expanded = bbox.get_expanded_box(ratio=0.25, max_x=50, max_y=32)
    assert expanded.to_xyxy() == [0, 5, 50, 32]
    assert expanded.get_shifted_box().to_xyxy() == [100, 205, 150, 232]

    # a negative shift that moves the box out of the image
    with pytest.raises(ValueError, match="non-negative"):
        BoundingBox((2, 2, 4, 4), shift_amount=(-5, 0)).to_shifted_xyxy()


@pytest.mark.parametrize(
    ("box", "shift_amount"),
    [
        pytest.param((1, 2, 3), (0, 0), id="three-coordinates"),
        pytest.param((5, 0, 1, 1), (0, 0), id="inverted"),
        pytest.param((-1, 0, 1, 1), (0, 0), id="negative"),
        pytest.param((0, 0, math.nan, 1), (0, 0), id="nan"),
        pytest.param((0, 0, math.inf, 1), (0, 0), id="inf"),
        pytest.param((0, 0, 1, 1), (0, 0, 0), id="three-shifts"),
    ],
)
def test_bounding_box_rejects_invalid_input(box: tuple, shift_amount: tuple) -> None:
    with pytest.raises(ValueError):
        BoundingBox(box, shift_amount=shift_amount)


def test_frozen_dataclasses() -> None:
    """BoundingBox and Category can not be changed after creation."""
    bbox = BoundingBox((10.0, 20.0, 30.0, 40.0))
    with pytest.raises(TypeError):
        bbox.box[0] = 99.0  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        bbox.shift_amount[0] = 99  # ty: ignore[invalid-assignment]
    with pytest.raises(dataclasses.FrozenInstanceError):
        bbox.box = (1.0, 2.0, 3.0, 4.0)  # ty: ignore[invalid-assignment]
    with pytest.raises(dataclasses.FrozenInstanceError):
        bbox.minx = 123.0  # ty: ignore[invalid-assignment]
    assert bbox.box == (10.0, 20.0, 30.0, 40.0)
    assert bbox.shift_amount == (0, 0)

    category = Category(id=5, name="person")
    with pytest.raises(dataclasses.FrozenInstanceError):
        category.id = 10  # ty: ignore[invalid-assignment]
    with pytest.raises(dataclasses.FrozenInstanceError):
        category.name = "cat"  # ty: ignore[invalid-assignment]
    assert (category.id, category.name) == (5, "person")
    assert repr(category) == "Category: <id: 5, name: person>"

    with pytest.raises(TypeError):
        Category(id="not-an-int", name="car")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        Category(id=1, name=123)  # ty: ignore[invalid-argument-type]


def test_mask() -> None:
    """Masks built from polygons, bool and float arrays agree, and shift into the full image."""
    mask = Mask(segmentation=[[1.0, 1.0, 325.0, 125.0, 250.0, 200.0, 5.0, 200.0]], full_shape=[500, 600])
    assert (mask.full_shape_height, mask.full_shape_width) == (500, 600)
    assert mask.bool_mask[11, 2]
    assert mask.shape == [500, 600]

    bool_mask = np.zeros(FULL_SHAPE, dtype=bool)
    bool_mask[1:4, 2:6] = True
    from_bool = Mask.from_bool_mask(bool_mask, full_shape=FULL_SHAPE)
    from_float = Mask.from_float_mask(bool_mask.astype(np.float32) * 0.9, full_shape=FULL_SHAPE)
    from_array = Mask(segmentation=np.array(from_bool.segmentation), full_shape=FULL_SHAPE)
    assert from_bool.segmentation == from_float.segmentation == from_array.segmentation
    np.testing.assert_array_equal(from_bool.bool_mask, bool_mask)
    assert from_bool.shift_amount == [0, 0]

    shifted = Mask(segmentation=SEGMENTATION, full_shape=FULL_SHAPE, shift_amount=[3, 5]).get_shifted_mask()
    assert shifted.shift_amount == [0, 0]
    assert shifted.segmentation == [[5.0, 6.0, 9.0, 6.0, 9.0, 9.0, 5.0, 9.0]]
    # x is clipped to the width of 12, y to the height of 10
    clipped = Mask(segmentation=SEGMENTATION, full_shape=FULL_SHAPE, shift_amount=[8, 8]).get_shifted_mask()
    assert clipped.segmentation == [[10.0, 9.0, 12.0, 9.0, 12.0, 10.0, 10.0, 10.0]]

    with pytest.raises(ValueError, match="full_shape"):
        Mask(segmentation=SEGMENTATION, full_shape=None)


@pytest.mark.parametrize("cls", [ObjectAnnotation, ObjectPrediction])
def test_object_annotation_constructors_agree(cls: type[ObjectAnnotation]) -> None:
    """A box given as xyxy, COCO bbox, COCO dict or polygon gives the same annotation."""
    bbox = [100, 200, 350, 330]
    coco_bbox = [100, 200, 250, 130]
    # Each COCO value fits in uint8, but the right and bottom edges do not.
    uint8_bbox = np.array(coco_bbox, dtype=np.uint8)
    kwargs: dict[str, Any] = {"category_name": "car", "full_shape": [1080, 1920], "shift_amount": [0, 0]}
    annotations = [
        cls(bbox=bbox, category_id=2, **kwargs),
        cls(bbox=np.array(bbox), category_id=2, **kwargs),
        cls.from_coco_bbox(bbox=coco_bbox, category_id=2, **kwargs),
        cls.from_coco_annotation_dict({"bbox": coco_bbox, "category_id": 2, "segmentation": []}, **kwargs),
        cls.from_coco_annotation_dict({"bbox": uint8_bbox, "category_id": 2, "segmentation": []}, **kwargs),
    ]
    for annotation in annotations:
        assert isinstance(annotation, cls)
        assert annotation.bbox.to_xyxy() == bbox
        assert (annotation.category.id, annotation.category.name) == (2, "car")
        assert annotation.mask is None

    # the segmentation constructors keep the mask, and the box is the polygon extent
    kwargs: dict[str, Any] = {"category_id": 1, "category_name": "box", "full_shape": FULL_SHAPE}
    bool_mask = np.zeros(FULL_SHAPE, dtype=bool)
    bool_mask[1:4, 2:6] = True
    annotations = [
        cls(segmentation=SEGMENTATION, **kwargs),
        cls(segmentation=np.array(SEGMENTATION), **kwargs),
        cls.from_coco_segmentation(segmentation=SEGMENTATION, **kwargs),
        cls.from_coco_annotation_dict({"segmentation": SEGMENTATION, "category_id": 1}, FULL_SHAPE, "box"),
        cls.from_bool_mask(bool_mask, **kwargs),
        cls.from_imantics_annotation(
            SimpleNamespace(category=SimpleNamespace(id=1, name="box"), mask=SimpleNamespace(array=bool_mask)),
            full_shape=FULL_SHAPE,
        ),
    ]
    for annotation in annotations:
        assert annotation.bbox.to_xyxy() == [2, 1, 6, 4]
        assert annotation.mask is not None
        assert annotation.mask.bool_mask[2, 3]

    # without a name the id is used
    assert cls(bbox=bbox, category_id=7).category.name == "7"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param({"bbox": [0, 0, 1, 1], "category_id": "1"}, "category_id", id="string-id"),
        pytest.param({"category_id": 1}, "bbox or segmentation", id="no-geometry"),
        pytest.param({"segmentation": [], "category_id": 1, "full_shape": [5, 5]}, "Invalid", id="empty-mask"),
    ],
)
def test_object_annotation_rejects_invalid_input(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ObjectAnnotation(**kwargs)


@pytest.mark.parametrize(
    ("bbox", "expected"),
    [
        pytest.param([900, 100, 950, 200], [800, 100, 800, 200], id="past-right-edge"),
        pytest.param([100, 700, 200, 750], [100, 600, 200, 600], id="past-bottom-edge"),
        pytest.param([-90, 100, -10, 200], [0, 100, 0, 200], id="left-of-image"),
        pytest.param([700, 100, 900, 200], [700, 100, 800, 200], id="crossing-right-edge"),
    ],
)
def test_object_annotation_clamps_boxes_outside_image(bbox: list[int], expected: list[int]) -> None:
    """Boxes reaching past an image edge stay the right way round after clamping."""
    annotation = ObjectAnnotation(bbox=bbox, category_id=0, full_shape=[600, 800])

    assert annotation.bbox.to_xyxy() == expected
    assert annotation.bbox.area >= 0


@pytest.mark.parametrize("with_mask", [False, True], ids=["bbox", "mask"])
@pytest.mark.parametrize("cls", [ObjectAnnotation, ObjectPrediction])
def test_object_annotation_conversions(cls: type[ObjectAnnotation], with_mask: bool) -> None:
    """Export to COCO, copy and shift, with and without a mask."""
    geometry: dict[str, Any] = {"segmentation": SEGMENTATION} if with_mask else {"bbox": [2, 1, 6, 4]}
    annotation = cls(**geometry, category_id=1, category_name="box", shift_amount=[3, 5], full_shape=FULL_SHAPE)

    coco_annotation = annotation.to_coco_annotation()
    assert coco_annotation.bbox == [2, 1, 4, 3]
    assert coco_annotation.area == 12
    assert (coco_annotation.category_id, coco_annotation.category_name) == (1, "box")
    assert bool(coco_annotation.segmentation) == with_mask

    coco_prediction = annotation.to_coco_prediction()
    assert coco_prediction.bbox == [2, 1, 4, 3]
    assert coco_prediction.score == (0.0 if cls is ObjectPrediction else 1)

    copy = annotation.deepcopy()
    assert copy is not annotation
    assert copy.bbox == annotation.bbox

    if isinstance(annotation, ObjectPrediction):
        shifted = annotation.get_shifted_object_prediction()
        assert isinstance(shifted, ObjectPrediction)
        assert "score: PredictionScore: <value: 0.0>" in repr(annotation)
    else:
        shifted = annotation.get_shifted_object_annotation()
        assert "ObjectAnnotation<" in repr(annotation)
    assert shifted.bbox.to_xyxy() == [5, 6, 9, 9]
    assert shifted.bbox.shift_amount == (0, 0)
    assert (shifted.mask is not None) == with_mask

    empty_mask = cls.get_empty_mask()
    assert (empty_mask.segmentation, empty_mask.full_shape) == ([], [0, 0])

    if importlib.util.find_spec("imantics") is None:
        with pytest.raises(ImportError, match="imantics"):
            annotation.to_imantics_annotation()


def test_object_annotation_from_bool_mask_covers_the_mask() -> None:
    """The bbox and COCO area of a mask annotation are those of the mask pixels."""
    bool_mask = np.zeros((40, 50), dtype=bool)
    bool_mask[10:20, 5:30] = True  # 25 pixels wide, 10 pixels high

    annotation = ObjectAnnotation.from_bool_mask(bool_mask, category_id=0, full_shape=[40, 50])

    assert annotation.bbox.to_xyxy() == [5, 10, 30, 20]
    coco_annotation = annotation.to_coco_annotation()
    assert coco_annotation.bbox == [5, 10, 25, 10]
    assert coco_annotation.area == 250
    assert annotation.mask is not None
    np.testing.assert_array_equal(annotation.mask.bool_mask, bool_mask)
