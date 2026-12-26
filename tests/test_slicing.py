"""Tests for image slicing functionality."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from sahi.slicing import (
    _slice_file_suffix,
    annotation_inside_slice,
    calc_ratio_and_slice,
    get_auto_slice_params,
    get_slice_bboxes,
    process_coco_annotations,
    shift_bboxes,
    shift_masks,
    slice_coco,
    slice_image,
)
from sahi.utils.coco import Coco, CocoAnnotation
from sahi.utils.cv import read_image
from sahi.utils.file import load_json, save_json

TERRAIN_PATH = "tests/data/coco_utils/terrain1.jpg"
TERRAIN_COCO = "tests/data/coco_utils/terrain1_coco.json"


def _terrain_input(kind: str) -> str | np.ndarray | Image.Image:
    if kind == "array":
        return read_image(TERRAIN_PATH)
    if kind == "pil":
        with Image.open(TERRAIN_PATH) as image:
            return image.copy()
    return TERRAIN_PATH


@pytest.mark.parametrize("kind", ["path", "array", "pil"])
@pytest.mark.parametrize(
    ("slice_kwargs", "starting_pixel_3", "bbox_15_1", "slice_shape"),
    [
        pytest.param(
            {"slice_height": 512, "slice_width": 512, "overlap_height_ratio": 0.1, "overlap_width_ratio": 0.4},
            [924, 0],
            [17, 186, 48, 152],
            (512, 512, 3),
            id="fixed-size",
        ),
        # a 2048x1365 image is high resolution, so it gets 18 slices of 682x512
        pytest.param({}, [924, 0], [17, 356, 48, 152], (682, 512, 3), id="auto-size"),
    ],
)
def test_slice_image(
    kind: str, slice_kwargs: dict, starting_pixel_3: list[int], bbox_15_1: list[int], slice_shape: tuple[int, ...]
) -> None:
    """Paths, arrays and PIL images give the same slices and sliced annotations."""
    coco = Coco.from_coco_dict_or_path(TERRAIN_COCO)
    result = slice_image(
        image=_terrain_input(kind),
        coco_annotation_list=coco.images[0].annotations,
        min_area_ratio=0.1,
        out_ext=".png",
        **slice_kwargs,
    )

    assert len(result) == len(result.images) == len(result.coco_images) == 18
    assert all(image.shape == slice_shape for image in result.images)
    assert result.coco_images[0].annotations == []
    assert result.coco_images[15].annotations[1].area == 7296
    assert result.coco_images[15].annotations[1].bbox == bbox_15_1
    assert result.starting_pixels[3] == result.sliced_image_list[3].starting_pixel == starting_pixel_3
    assert result[3]["starting_pixel"] == starting_pixel_3
    assert result[0]["filename"] == result.filenames[0]
    assert [item["starting_pixel"] for item in result[0:4]] == result.starting_pixels[:4]
    for index in ([1, 3], (1, 3), np.array([1, 3])):
        assert [item["starting_pixel"] for item in result[index]] == [result.starting_pixels[i] for i in (1, 3)]
    with pytest.raises(NotImplementedError):
        result["0"]  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="SlicedImage instance"):
        result.add_sliced_image(result[0])  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("height", "width", "params", "num_slices"),
    [
        # low resolution: one slice of the whole image
        pytest.param(300, 300, (300, 300, 300, 300), 1, id="low-square"),
        pytest.param(640, 480, (480, 640, 480, 640), 1, id="low-vertical"),
        # medium resolution: split in two along the long side
        pytest.param(1024, 1024, (819, 819, 1024, 1024), 1, id="medium-square"),
        pytest.param(960, 1336, (534, 768, 668, 960), 6, id="medium-horizontal"),
        pytest.param(2048, 1024, (819, 819, 1024, 1024), 6, id="medium-vertical"),
        pytest.param(1365, 2048, (204, 272, 512, 682), 18, id="high-horizontal"),
        pytest.param(8192, 4096, (409, 409, 1024, 1024), 78, id="ultra-high-vertical"),
        pytest.param(6380, 6380, (638, 638, 1595, 1595), 36, id="ultra-high-square"),
    ],
)
def test_auto_slice_params(height: int, width: int, params: tuple, num_slices: int) -> None:
    """The slice size and overlap follow the image resolution and orientation."""
    assert get_auto_slice_params(height=height, width=width) == params
    assert len(get_slice_bboxes(height, width, auto_slice_resolution=True)) == num_slices


def test_slicing_rejects_invalid_input() -> None:
    with pytest.raises(ValueError, match="Invalid orientation"):
        calc_ratio_and_slice("diagonal")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="slice width and height are not provided"):
        get_slice_bboxes(100, 100, auto_slice_resolution=False)
    with pytest.raises(RuntimeError, match="invalid image size"):
        slice_image(np.zeros((0, 5, 3), dtype=np.uint8), slice_height=4, slice_width=4)


@pytest.mark.parametrize(
    ("bbox", "inside"),
    [
        pytest.param([10, 10, 5, 5], True, id="inside"),
        pytest.param([18, 18, 5, 5], True, id="overlapping"),
        pytest.param([20, 5, 5, 5], False, id="right"),
        pytest.param([5, 20, 5, 5], False, id="below"),
        pytest.param([-5, 5, 5, 5], False, id="left"),
        pytest.param([5, -5, 5, 5], False, id="above"),
    ],
)
def test_annotation_inside_slice(bbox: list[int], inside: bool) -> None:
    """Touching the slice border is not inside, as in the vectorized check slice_image uses."""
    assert annotation_inside_slice({"bbox": bbox}, [0, 0, 20, 20]) is inside
    annotation = CocoAnnotation(bbox=bbox, category_id=1, category_name="car")
    assert bool(process_coco_annotations([annotation], [0, 0, 20, 20], min_area_ratio=0)) is inside


@pytest.mark.parametrize("ratio", [-0.5, -0.01, 1.0, 1.5])
@pytest.mark.parametrize("on_height", [True, False], ids=["height", "width"])
def test_get_slice_bboxes_rejects_overlap_ratio_out_of_range(on_height: bool, ratio: float) -> None:
    """A negative ratio would leave gaps between slices, and 1.0 or more would never advance."""
    height_ratio, width_ratio = (ratio, 0.2) if on_height else (0.2, ratio)
    with pytest.raises(ValueError, match="Overlap ratio must be"):
        get_slice_bboxes(
            100,
            100,
            slice_height=40,
            slice_width=40,
            overlap_height_ratio=height_ratio,
            overlap_width_ratio=width_ratio,
        )


def test_get_slice_bboxes_rejects_negative_slice_size() -> None:
    """A negative slice size raises instead of looping forever."""
    with pytest.raises(ValueError, match="Slice size can not be negative"):
        get_slice_bboxes(100, 100, slice_height=40, slice_width=-40)


@pytest.mark.parametrize("ratio", [0.0, 0.2, 0.99])
def test_get_slice_bboxes_covers_every_pixel(ratio: float) -> None:
    """Ratios in [0, 1) cover the whole image."""
    covered = np.zeros((100, 100), dtype=bool)
    for x_min, y_min, x_max, y_max in get_slice_bboxes(
        100, 100, slice_height=40, slice_width=40, overlap_height_ratio=ratio, overlap_width_ratio=ratio
    ):
        covered[y_min:y_max, x_min:x_max] = True
    assert covered.all()


@pytest.mark.parametrize(
    ("slice_kwargs", "num_positive", "num_all", "num_annotations", "bbox_2", "image_id_2"),
    [
        pytest.param(
            {"slice_height": 512, "slice_width": 512, "overlap_height_ratio": 0.1, "overlap_width_ratio": 0.4},
            5,
            18,
            14,
            [340, 204, 73, 171],
            (2, 14),
            id="fixed-size",
        ),
        # the default 512 px slices with 0.2 overlap
        pytest.param({}, 8, 20, 22, [238, 237, 73, 171], (2, 12), id="default-size"),
    ],
)
def test_slice_coco(
    tmp_path: Path,
    slice_kwargs: dict,
    num_positive: int,
    num_all: int,
    num_annotations: int,
    bbox_2: list[int],
    image_id_2: tuple[int, int],
) -> None:
    """Slicing a COCO file keeps or drops the slices without annotations, and exports what it keeps."""
    for ignore_negative_samples, num_images, image_id in (
        (True, num_positive, image_id_2[0]),
        (False, num_all, image_id_2[1]),
    ):
        output_dir = tmp_path / str(ignore_negative_samples)
        coco_dict, save_path = slice_coco(
            coco_annotation_file_path=TERRAIN_COCO,
            image_dir="tests/data/coco_utils/",
            output_coco_annotation_file_name="test_out",
            output_dir=str(output_dir),
            ignore_negative_samples=ignore_negative_samples,
            min_area_ratio=0.1,
            out_ext=".png",
            verbose=False,
            **slice_kwargs,
        )

        assert len(coco_dict["images"]) == num_images
        assert (coco_dict["images"][1]["height"], coco_dict["images"][1]["width"]) == (512, 512)
        assert len(coco_dict["annotations"]) == num_annotations
        annotation = coco_dict["annotations"][2]
        assert (annotation["id"], annotation["image_id"], annotation["category_id"]) == (3, image_id, 1)
        assert (annotation["area"], annotation["bbox"]) == (12483, bbox_2)
        assert {p.name for p in output_dir.glob("*.png")} == {im["file_name"] for im in coco_dict["images"]}
        assert save_path == str(output_dir / "test_out_coco.json")


def test_slice_coco_with_a_two_point_polygon(tmp_path: Path) -> None:
    """An annotation with a 2 point polygon is left out, the other annotations are sliced as before."""
    coco_dict = load_json(TERRAIN_COCO)
    expected, _ = slice_coco(TERRAIN_COCO, "tests/data/coco_utils/", "out", output_dir=None)
    coco_dict["annotations"].append(
        {**coco_dict["annotations"][0], "id": 100, "segmentation": [[500, 1040, 600, 1100]]}
    )
    coco_path = str(tmp_path / "two_points.json")
    save_json(coco_dict, coco_path)

    sliced, _ = slice_coco(coco_path, "tests/data/coco_utils/", "out", output_dir=None)
    assert expected["annotations"]
    assert sliced == expected


def test_slice_coco_skips_images_with_invalid_annotations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An image whose annotations shapely can't slice is left out with a warning."""
    from shapely.errors import TopologicalError

    import sahi.slicing

    def fail(**kwargs: Any) -> None:
        raise TopologicalError("bad polygon")

    monkeypatch.setattr(sahi.slicing, "slice_image", fail)
    coco_dict, save_path = slice_coco(TERRAIN_COCO, "tests/data/coco_utils/", "out", output_dir=None)
    assert (coco_dict["images"], coco_dict["annotations"], save_path) == ([], [], "")


@pytest.mark.parametrize(
    "degenerate_annotation",
    [
        CocoAnnotation(segmentation=[[20, 20, 21, 20, 20.5, 21]], category_id=1, category_name="car"),
        CocoAnnotation(bbox=[20, 20, 0, 5], category_id=1, category_name="car"),
    ],
    ids=["sub-pixel polygon", "zero-width bbox"],
)
def test_process_coco_annotations_skips_zero_area(degenerate_annotation: CocoAnnotation) -> None:
    """A zero-area annotation is skipped instead of stopping the slicing."""
    annotation = CocoAnnotation(bbox=[10, 10, 30, 30], category_id=1, category_name="car")

    sliced = process_coco_annotations([annotation, degenerate_annotation], [0, 0, 50, 50], min_area_ratio=0.1)

    assert [sliced_annotation.bbox for sliced_annotation in sliced] == [[10, 10, 30, 30]]


def test_shift_bboxes() -> None:
    """Test shifting bounding boxes with different input types."""
    import torch

    bboxes = [[1, 2, 3, 4]]
    shift_x = 10
    shift_y = 20
    shifted_bboxes = shift_bboxes(bboxes=bboxes, offset=[shift_x, shift_y])
    assert shifted_bboxes == [[11, 22, 13, 24]]
    assert isinstance(shifted_bboxes, list)

    np_bboxes = np.array([[1, 2, 3, 4]])
    shifted_np_bboxes = shift_bboxes(bboxes=np_bboxes, offset=[shift_x, shift_y])
    assert shifted_np_bboxes.tolist() == [[11, 22, 13, 24]]
    assert isinstance(shifted_np_bboxes, np.ndarray)

    torch_bboxes = torch.tensor([[1, 2, 3, 4]])
    shifted_torch_bboxes = shift_bboxes(bboxes=torch_bboxes, offset=[shift_x, shift_y])
    assert shifted_torch_bboxes.tolist() == [[11, 22, 13, 24]]
    assert isinstance(shifted_torch_bboxes, torch.Tensor)


@pytest.mark.parametrize(
    "image, out_ext, expected",
    [
        # a path is not a PIL image, so it carries no filename to inherit and exports png
        ("source.jpg", None, ".png"),
        ("source.bmp", None, ".png"),
        (np.zeros((4, 4, 3), dtype=np.uint8), None, ".png"),
        ("source.bmp", ".tif", ".tif"),
    ],
)
def test_slice_file_suffix(image: str | np.ndarray, out_ext: str | None, expected: str) -> None:
    """Exported slices keep the extension chosen before slicing switched to an array."""
    assert _slice_file_suffix(image, out_ext) == expected


def test_slice_file_suffix_inherits_a_lossless_source_extension(tmp_path: Path) -> None:
    """An open PIL image is the only input carrying a filename, and a lossless one is kept."""
    bmp_path = tmp_path / "source.bmp"
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(bmp_path)

    with Image.open(bmp_path) as image:
        assert _slice_file_suffix(image) == ".bmp"


def test_slice_image_from_path_matches_array_input() -> None:
    """Slicing a path gives the same slices, and the same png export suffix, as slicing its array."""
    image_path = "tests/data/coco_utils/terrain1.jpg"
    kwargs: dict[str, Any] = dict(
        slice_height=512, slice_width=512, overlap_height_ratio=0.2, overlap_width_ratio=0.2, verbose=False
    )

    from_path = slice_image(image=image_path, **kwargs)
    from_array = slice_image(image=read_image(image_path), **kwargs)

    assert len(from_path) == len(from_array)
    for path_slice, array_slice in zip(from_path.images, from_array.images):
        np.testing.assert_array_equal(path_slice, array_slice)
    # a lossy source exports as png, so repeated slicing does not compound the compression
    assert all(name.endswith(".png") for name in from_path.filenames)


def test_shift_masks() -> None:
    """Test shifting mask arrays."""
    masks = np.zeros((3, 30, 30), dtype=bool)
    shift_x = 10
    shift_y = 20
    full_shape = [720, 1280]
    shifted_masks = shift_masks(masks=masks, offset=[shift_x, shift_y], full_shape=full_shape)
    assert shifted_masks.shape == (3, 720, 1280)
    assert isinstance(shifted_masks, np.ndarray)


def test_shift_masks_moves_the_mask_pixels() -> None:
    """Each slice mask lands in the full image at its offset."""
    masks = np.zeros((2, 30, 30), dtype=bool)
    masks[0, 5:15, 5:15] = True
    masks[1, 20:25, 3:9] = True
    shift_x = 10
    shift_y = 20
    full_shape = [100, 100]
    shifted_masks = shift_masks(masks=masks, offset=[shift_x, shift_y], full_shape=full_shape)

    expected = np.zeros((2, 100, 100), dtype=bool)
    expected[:, shift_y : shift_y + 30, shift_x : shift_x + 30] = masks
    np.testing.assert_array_equal(shifted_masks, expected)


def test_shift_masks_empty_batch() -> None:
    """A tile without detections still has a batch dimension, and no masks stay None."""
    shifted = shift_masks(np.empty((0, 8, 12), dtype=bool), [3, 4], [20, 30])
    assert shifted.shape == (0, 20, 30)
    assert shifted.dtype == np.bool_
    assert shift_masks(None, [3, 4], [20, 30]) is None  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("offset", [(2, 1), (-2, -1), (7, 5), (-7, -5)])
def test_shift_masks_clips_to_image(offset: tuple[int, int]) -> None:
    """Only pixels inside the destination image should survive translation."""
    masks = np.eye(5, 7, dtype=bool)[None, :, :]
    shifted = shift_masks(masks, offset, [5, 7])
    x, y = offset
    expected = np.zeros_like(masks)
    for i in range(5):
        if 0 <= i + y < 5 and 0 <= i + x < 7:
            expected[0, i + y, i + x] = True
    np.testing.assert_array_equal(shifted, expected)


def test_shift_masks_float_offset_and_list_input() -> None:
    """Float offsets and shapes and a list of 2D masks give the same result as int inputs."""
    masks = np.eye(5, 7, dtype=bool)[None, :, :]
    expected = shift_masks(masks, [3, 2], [20, 30])
    shifted = shift_masks([masks[0]], [3.0, 2.0], [20.0, 30.0])
    assert shifted.shape == (1, 20, 30)
    np.testing.assert_array_equal(shifted, expected)


def test_slice_image_empty_annotations(tmp_path: Path) -> None:
    """Distinguish an empty annotation list from unlabeled inference input."""
    image = np.zeros((8, 8, 3), dtype=np.uint8)

    result = slice_image(
        image,
        coco_annotation_list=[],
        output_file_name="empty",
        output_dir=str(tmp_path),
        slice_height=4,
        slice_width=4,
        ignore_negative_samples=True,
    )

    assert len(result) == 0

    assert not list(tmp_path.iterdir())

    assert (
        len(
            slice_image(
                image,
                slice_height=4,
                slice_width=4,
                ignore_negative_samples=True,
            )
        )
        == 4
    )
