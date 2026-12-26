"""Tests for the polygon geometry."""

import numpy as np
import pytest

from sahi.utils.coco import CocoAnnotation
from sahi.utils.polygon import clean_polygons, clip_polygons, polygon_areas, polygon_bounds

SQUARE = [0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0]
TRIANGLE = [1.0, 1.0, 325.0, 125.0, 250.0, 200.0, 5.0, 200.0]
# opens to the right, so a cut through both arms gives two parts
U_SHAPE = [0.0, 0.0, 10.0, 0.0, 10.0, 2.0, 2.0, 2.0, 2.0, 8.0, 10.0, 8.0, 10.0, 10.0, 0.0, 10.0]


@pytest.mark.parametrize(
    ("segmentation", "expected"),
    [
        pytest.param([[0, 0, 10, 0, 10, 10, 0, 10]], [SQUARE], id="ints"),
        pytest.param([[*SQUARE, 0, 0]], [SQUARE], id="closed"),
        pytest.param([[*SQUARE, 7]], [SQUARE], id="odd-length"),
        pytest.param([SQUARE, [], [5, 5], [5, 5, 6, 6]], [SQUARE], id="empty-point-line"),
        pytest.param([[0, 0, 5, 5, 9, 9, 2, 2]], [], id="flat"),
    ],
)
def test_clean_polygons(segmentation: list, expected: list) -> None:
    assert clean_polygons(segmentation) == expected


@pytest.mark.parametrize(
    ("segmentation", "area"),
    [
        pytest.param([], 0, id="empty"),
        pytest.param([SQUARE], 100, id="square"),
        pytest.param([SQUARE[::-1]], 100, id="other-direction"),
        pytest.param([TRIANGLE], 41177.5, id="slanted"),
        pytest.param([SQUARE, [20, 20, 22, 20, 22, 22, 20, 22]], 104, id="two-parts"),
        pytest.param([SQUARE, [2, 2, 4, 2, 4, 4, 2, 4]], 96, id="hole"),
        pytest.param([[0, 0, 4, 4, 4, 0, 0, 4]], 8, id="bowtie"),
        pytest.param([SQUARE, [5, 5, 15, 5, 15, 15, 5, 15]], 150, id="overlap"),
    ],
)
def test_polygon_areas(segmentation: list, area: float) -> None:
    """Areas follow the even-odd rule, alone and measured together with other shapes."""
    assert polygon_areas([segmentation]) == pytest.approx([area])
    assert polygon_areas([[SQUARE], segmentation, [U_SHAPE]] * 400) == pytest.approx([100, area, 52] * 400)


@pytest.mark.parametrize(
    ("box", "area", "parts", "bounds"),
    [
        pytest.param([-1, -1, 11, 11], 52, 1, (0, 0, 10, 10), id="all-inside"),
        pytest.param([0, 0, 10, 10], 52, 1, (0, 0, 10, 10), id="same-size"),
        pytest.param([5, 0, 10, 10], 20, 2, (5, 0, 10, 10), id="two-arms"),
        pytest.param([0, 1, 1, 9], 8, 1, (0, 1, 1, 9), id="spine"),
        pytest.param([5, 1, 20, 9], 10, 2, (5, 1, 10, 9), id="corners"),
        # the inner side of the shape only touches the box
        pytest.param([2, 2, 10, 8], 0, 0, None, id="touching"),
        pytest.param([20, 20, 30, 30], 0, 0, None, id="outside"),
    ],
)
def test_clip_polygons(box: list, area: float, parts: int, bounds: tuple | None) -> None:
    clipped = clip_polygons([U_SHAPE], box)
    assert len(clipped) == parts
    assert polygon_areas([clipped]) == pytest.approx([area])
    assert bounds is None or polygon_bounds(clipped) == bounds


def test_clip_keeps_holes() -> None:
    """Tiles add up to the area of the shape, also when a cut goes through a hole."""
    shape = [SQUARE, [2.0, 2.0, 8.0, 3.0, 7.0, 8.0, 3.0, 7.0]]
    corners = [(x, y) for x in (0, 2.5, 5, 7.5) for y in (0, 2.5, 5, 7.5)]
    tiles = [clip_polygons(shape, [x, y, x + 2.5, y + 2.5]) for x, y in corners]
    assert polygon_areas(tiles).sum() == pytest.approx(polygon_areas([shape])[0])


def test_sliced_annotation() -> None:
    """A sliced annotation is moved to the slice and its polygon agrees with its bbox."""
    annotation = CocoAnnotation(segmentation=[TRIANGLE], category_id=1, category_name="car")
    assert (annotation.area, annotation.bbox) == (41177, [1, 1, 324, 199])

    sliced = annotation.get_sliced_coco_annotation([1, 1, 257, 257])
    assert sliced.bbox == [0, 0, 256, 199]
    points = np.reshape(sliced.segmentation[0], (-1, 2)).round(4).tolist()
    assert sorted(points) == [[0, 0], [4, 199], [249, 199], [256, 97.9753], [256, 192]]

    empty = annotation.get_sliced_coco_annotation([300, 300, 556, 556])
    assert (empty.area, empty.bbox, empty.segmentation) == (0, [], [])
