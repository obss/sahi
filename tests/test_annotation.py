"""Tests for annotation module."""

import pytest

from sahi.logger import logger


class TestAnnotation:
    """Test cases for SAHI annotation classes."""

    def test_bounding_box(self) -> None:
        """Test BoundingBox creation and property access."""
        from sahi.annotation import BoundingBox

        bbox_minmax = [30.0, 30.0, 100.0, 150.0]
        shift_amount = (50, 40)

        bbox = BoundingBox(bbox_minmax)
        expanded_bbox = bbox.get_expanded_box(ratio=0.1)

        bbox = BoundingBox(bbox_minmax, shift_amount=shift_amount)
        shifted_bbox = bbox.get_shifted_box()

        # compare
        assert expanded_bbox.to_xywh() == [23.0, 18.0, 84.0, 144.0]
        assert expanded_bbox.to_xyxy() == [23.0, 18.0, 107.0, 162.0]
        assert shifted_bbox.to_xyxy() == [80.0, 70.0, 150.0, 190.0]

    def test_expanded_box_keeps_slice_offset(self) -> None:
        """Expand and clip in slice coordinates before shifting to the full image."""
        from sahi.annotation import BoundingBox

        bbox = BoundingBox((2, 10, 42, 30), shift_amount=(100, 200))
        assert bbox.get_expanded_box(ratio=0).to_shifted_xyxy() == bbox.to_shifted_xyxy()

        expanded = bbox.get_expanded_box(ratio=0.25, max_x=50, max_y=32)
        assert expanded.to_xyxy() == [0, 5, 50, 32]
        assert expanded.get_shifted_box().to_xyxy() == [100, 205, 150, 232]

    def test_bounding_box_rejects_inverted_and_non_finite(self) -> None:
        """Inverted or non-finite coordinates must not slip past validation."""
        from sahi.annotation import BoundingBox

        for box in [
            (50.0, 50.0, 10.0, 10.0),  # inverted on both axes
            (50.0, 10.0, 10.0, 50.0),  # inverted x only
            (10.0, 50.0, 50.0, 10.0),  # inverted y only
            (float("nan"), 0.0, 10.0, 10.0),
            (0.0, 0.0, float("inf"), 10.0),
            (0.0, 0.0, 10.0, float("inf")),
        ]:
            with pytest.raises(ValueError, match="maxx >= minx"):
                BoundingBox(box)

        # Zero-area boxes remain valid
        assert BoundingBox((10.0, 10.0, 10.0, 10.0)).area == 0

    def test_expanded_box_respects_zero_max(self) -> None:
        """max_x/max_y of 0 are real bounds, not "no bound"."""
        from sahi.annotation import BoundingBox

        expanded = BoundingBox((10, 10, 50, 50)).get_expanded_box(0.1, max_x=0, max_y=0)
        assert expanded.to_xyxy() == [0, 0, 0, 0]

    def test_bounding_box_immutability(self) -> None:
        """Test that BoundingBox instances are immutable."""
        import dataclasses

        from sahi.annotation import BoundingBox

        bbox_tuple = (10.0, 20.0, 30.0, 40.0)
        bbox = BoundingBox(bbox_tuple)

        # Attempt to mutate the box tuple directly
        with pytest.raises(TypeError):
            bbox.box[0] = 99.0  # ty: ignore[invalid-assignment]

        # Attempt to mutate the shift_amount tuple directly
        with pytest.raises(TypeError):
            bbox.shift_amount[0] = 99  # ty: ignore[invalid-assignment]

        # Attempt to assign a new value to an attribute
        with pytest.raises(dataclasses.FrozenInstanceError):
            bbox.box = (1.0, 2.0, 3.0, 4.0)  # ty: ignore[invalid-assignment]

        # Attempt to assign a new value to a property
        with pytest.raises(dataclasses.FrozenInstanceError):
            bbox.minx = 123.0  # ty: ignore[invalid-assignment]

        # Confirm the values remain unchanged
        assert bbox.box == bbox_tuple
        assert bbox.shift_amount == (0, 0)

    def test_category(self) -> None:
        """Test Category creation and type validation."""
        from sahi.annotation import Category

        category_id = 1
        category_name = "car"
        category = Category(id=category_id, name=category_name)
        assert category.id == category_id
        assert category.name == category_name

        # id must be int
        with pytest.raises(TypeError):
            Category(id="not-an-int", name="car")  # ty: ignore[invalid-argument-type]

        # name must be str
        with pytest.raises(TypeError):
            Category(id=1, name=123)  # ty: ignore[invalid-argument-type]

    def test_category_immutability(self) -> None:
        """Test that Category instances are immutable."""
        import dataclasses

        from sahi.annotation import Category

        category = Category(id=5, name="person")

        # Attempt to mutate the id directly
        with pytest.raises(dataclasses.FrozenInstanceError):
            category.id = 10  # ty: ignore[invalid-assignment]

        # Attempt to mutate the name directly
        with pytest.raises(dataclasses.FrozenInstanceError):
            category.name = "cat"  # ty: ignore[invalid-assignment]

        # Confirm the values remain unchanged
        assert category.id == 5
        assert category.name == "person"

    def test_mask(self) -> None:
        """Test Mask creation from COCO segmentation format."""
        from sahi.annotation import Mask

        coco_segmentation = [[1.0, 1.0, 325.0, 125.0, 250.0, 200.0, 5.0, 200.0]]
        full_shape_height, full_shape_width = 500, 600
        full_shape = [full_shape_height, full_shape_width]

        mask = Mask(segmentation=coco_segmentation, full_shape=full_shape)

        assert mask.full_shape_height == full_shape_height
        assert mask.full_shape_width == full_shape_width
        logger.debug(f"{type(mask.bool_mask[11, 2])=} {mask.bool_mask[11, 2]=}")
        assert mask.bool_mask[11, 2]

    def test_object_annotation(self) -> None:
        """Test ObjectAnnotation creation from various formats."""
        from sahi.annotation import ObjectAnnotation

        bbox = [100, 200, 150, 230]
        coco_bbox = [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]]
        category_id = 2
        category_name = "car"
        shift_amount = [0, 0]
        image_height = 1080
        image_width = 1920
        full_shape = [image_height, image_width]

        object_annotation1 = ObjectAnnotation(
            bbox=bbox,
            category_id=category_id,
            category_name=category_name,
            shift_amount=shift_amount,
            full_shape=full_shape,
        )

        object_annotation2 = ObjectAnnotation.from_coco_annotation_dict(
            annotation_dict={"bbox": coco_bbox, "category_id": category_id, "segmentation": []},
            category_name=category_name,
            full_shape=full_shape,
            shift_amount=shift_amount,
        )

        object_annotation3 = ObjectAnnotation.from_coco_bbox(
            bbox=coco_bbox,
            category_id=category_id,
            category_name=category_name,
            full_shape=full_shape,
            shift_amount=shift_amount,
        )

        assert object_annotation1.bbox.minx == bbox[0]
        assert object_annotation1.bbox.miny == bbox[1]
        assert object_annotation1.bbox.maxx == bbox[2]
        assert object_annotation1.bbox.maxy == bbox[3]
        assert object_annotation1.category.id == category_id
        assert object_annotation1.category.name == category_name

        assert object_annotation2.bbox.minx == bbox[0]
        assert object_annotation2.bbox.miny == bbox[1]
        assert object_annotation2.bbox.maxx == bbox[2]
        assert object_annotation2.bbox.maxy == bbox[3]
        assert object_annotation2.category.id == category_id
        assert object_annotation2.category.name == category_name

        assert object_annotation3.bbox.minx == bbox[0]
        assert object_annotation3.bbox.miny == bbox[1]
        assert object_annotation3.bbox.maxx == bbox[2]
        assert object_annotation3.bbox.maxy == bbox[3]
        assert object_annotation3.category.id == category_id
        assert object_annotation3.category.name == category_name

    @pytest.mark.parametrize(
        ("bbox", "expected"),
        [
            pytest.param([900, 100, 950, 200], [800, 100, 800, 200], id="past-right-edge"),
            pytest.param([100, 700, 200, 750], [100, 600, 200, 600], id="past-bottom-edge"),
            pytest.param([-90, 100, -10, 200], [0, 100, 0, 200], id="left-of-image"),
            pytest.param([700, 100, 900, 200], [700, 100, 800, 200], id="crossing-right-edge"),
        ],
    )
    def test_object_annotation_clamps_boxes_outside_image(self, bbox: list[int], expected: list[int]) -> None:
        """Boxes reaching past an image edge stay the right way round after clamping."""
        from sahi.annotation import ObjectAnnotation

        annotation = ObjectAnnotation(bbox=bbox, category_id=0, full_shape=[600, 800])

        assert annotation.bbox.to_xyxy() == expected
        assert annotation.bbox.area >= 0

    def test_object_annotation_from_bool_mask_covers_the_mask(self) -> None:
        """The bbox and COCO area of a mask annotation are those of the mask pixels."""
        import numpy as np

        from sahi.annotation import ObjectAnnotation

        bool_mask = np.zeros((40, 50), dtype=bool)
        bool_mask[10:20, 5:30] = True  # 25 pixels wide, 10 pixels high

        annotation = ObjectAnnotation.from_bool_mask(bool_mask, category_id=0, full_shape=[40, 50])

        assert annotation.bbox.to_xyxy() == [5, 10, 30, 20]
        coco_annotation = annotation.to_coco_annotation()
        assert coco_annotation.bbox == [5, 10, 25, 10]
        assert coco_annotation.area == 250
        assert annotation.mask is not None
        np.testing.assert_array_equal(annotation.mask.bool_mask, bool_mask)
