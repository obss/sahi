"""Tests for image slicing functionality."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from sahi.slicing import (
    _slice_file_suffix,
    get_slice_bboxes,
    process_coco_annotations,
    shift_bboxes,
    shift_masks,
    slice_coco,
    slice_image,
)
from sahi.utils.coco import Coco, CocoAnnotation
from sahi.utils.cv import read_image


class TestSlicing:
    """Test image slicing functionality."""

    def test_slice_image(self) -> None:
        """Test slicing an image with multiple input formats."""
        # read coco file
        coco_path = "tests/data/coco_utils/terrain1_coco.json"
        coco = Coco.from_coco_dict_or_path(coco_path)

        output_file_name = None
        output_dir = None
        image_path = "tests/data/coco_utils/" + coco.images[0].file_name
        slice_image_result = slice_image(
            image=image_path,
            coco_annotation_list=coco.images[0].annotations,
            output_file_name=output_file_name,
            output_dir=output_dir,
            slice_height=512,
            slice_width=512,
            overlap_height_ratio=0.1,
            overlap_width_ratio=0.4,
            min_area_ratio=0.1,
            out_ext=".png",
            verbose=False,
        )

        assert len(slice_image_result) == 18
        assert len(slice_image_result.images) == 18
        assert len(slice_image_result.coco_images) == 18
        assert slice_image_result.coco_images[0].annotations == []
        assert slice_image_result.coco_images[15].annotations[1].area == 7296
        assert slice_image_result.coco_images[15].annotations[1].bbox == [17, 186, 48, 152]
        assert isinstance(slice_image_result[0], dict)
        assert slice_image_result[0]["image"].shape == (512, 512, 3)
        assert slice_image_result[3]["starting_pixel"] == [924, 0]
        assert isinstance(slice_image_result[0:4], list)
        assert len(slice_image_result[0:4]) == 4

        image_cv = read_image(image_path)
        slice_image_result = slice_image(
            image=image_cv,
            coco_annotation_list=coco.images[0].annotations,
            output_file_name=output_file_name,
            output_dir=output_dir,
            slice_height=512,
            slice_width=512,
            overlap_height_ratio=0.1,
            overlap_width_ratio=0.4,
            min_area_ratio=0.1,
            out_ext=".png",
            verbose=False,
        )

        assert len(slice_image_result.images) == 18
        assert len(slice_image_result.coco_images) == 18
        assert slice_image_result.coco_images[0].annotations == []
        assert slice_image_result.coco_images[15].annotations[1].area == 7296
        assert slice_image_result.coco_images[15].annotations[1].bbox == [17, 186, 48, 152]

        image_pil = Image.open(image_path)
        slice_image_result = slice_image(
            image=image_pil,
            coco_annotation_list=coco.images[0].annotations,
            output_file_name=output_file_name,
            output_dir=output_dir,
            slice_height=512,
            slice_width=512,
            overlap_height_ratio=0.1,
            overlap_width_ratio=0.4,
            min_area_ratio=0.1,
            out_ext=".png",
            verbose=False,
        )

        assert len(slice_image_result.images) == 18
        assert len(slice_image_result.coco_images) == 18
        assert slice_image_result.coco_images[0].annotations == []
        assert slice_image_result.coco_images[15].annotations[1].area == 7296
        assert slice_image_result.coco_images[15].annotations[1].bbox == [17, 186, 48, 152]

    @pytest.mark.parametrize("ratio", [-0.5, -0.01, 1.0, 1.5])
    @pytest.mark.parametrize("on_height", [True, False], ids=["height", "width"])
    def test_get_slice_bboxes_rejects_overlap_ratio_out_of_range(self, on_height: bool, ratio: float) -> None:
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

    def test_get_slice_bboxes_rejects_negative_slice_size(self) -> None:
        """A negative slice size raises instead of looping forever."""
        with pytest.raises(ValueError, match="Slice size can not be negative"):
            get_slice_bboxes(100, 100, slice_height=40, slice_width=-40)

    @pytest.mark.parametrize("ratio", [0.0, 0.2, 0.99])
    def test_get_slice_bboxes_covers_every_pixel(self, ratio: float) -> None:
        """Ratios in [0, 1) cover the whole image."""
        covered = np.zeros((100, 100), dtype=bool)
        for x_min, y_min, x_max, y_max in get_slice_bboxes(
            100, 100, slice_height=40, slice_width=40, overlap_height_ratio=ratio, overlap_width_ratio=ratio
        ):
            covered[y_min:y_max, x_min:x_max] = True
        assert covered.all()

    def test_slice_coco(self, tmp_path: Path) -> None:
        """Test slicing COCO annotations and images."""
        coco_annotation_file_path = "tests/data/coco_utils/terrain1_coco.json"
        image_dir = "tests/data/coco_utils/"
        output_coco_annotation_file_name = "test_out"
        output_dir = str(tmp_path / "positive")
        ignore_negative_samples = True
        coco_dict, _ = slice_coco(
            coco_annotation_file_path=coco_annotation_file_path,
            image_dir=image_dir,
            output_coco_annotation_file_name=output_coco_annotation_file_name,
            output_dir=output_dir,
            ignore_negative_samples=ignore_negative_samples,
            slice_height=512,
            slice_width=512,
            overlap_height_ratio=0.1,
            overlap_width_ratio=0.4,
            min_area_ratio=0.1,
            out_ext=".png",
            verbose=False,
        )

        assert len(coco_dict["images"]) == 5
        assert coco_dict["images"][1]["height"] == 512
        assert coco_dict["images"][1]["width"] == 512
        assert len(coco_dict["annotations"]) == 14
        assert coco_dict["annotations"][2]["id"] == 3
        assert coco_dict["annotations"][2]["image_id"] == 2
        assert coco_dict["annotations"][2]["category_id"] == 1
        assert coco_dict["annotations"][2]["area"] == 12483
        assert coco_dict["annotations"][2]["bbox"] == [340, 204, 73, 171]

        assert {p.name for p in Path(output_dir).glob("*.png")} == {im["file_name"] for im in coco_dict["images"]}

        coco_annotation_file_path = "tests/data/coco_utils/terrain1_coco.json"
        image_dir = "tests/data/coco_utils/"
        output_coco_annotation_file_name = "test_out"
        output_dir = str(tmp_path / "all")
        ignore_negative_samples = False
        coco_dict, _ = slice_coco(
            coco_annotation_file_path=coco_annotation_file_path,
            image_dir=image_dir,
            output_coco_annotation_file_name=output_coco_annotation_file_name,
            output_dir=output_dir,
            ignore_negative_samples=ignore_negative_samples,
            slice_height=512,
            slice_width=512,
            overlap_height_ratio=0.1,
            overlap_width_ratio=0.4,
            min_area_ratio=0.1,
            out_ext=".png",
            verbose=False,
        )

        assert len(coco_dict["images"]) == 18
        assert coco_dict["images"][1]["height"] == 512
        assert coco_dict["images"][1]["width"] == 512
        assert len(coco_dict["annotations"]) == 14
        assert coco_dict["annotations"][2]["id"] == 3
        assert coco_dict["annotations"][2]["image_id"] == 14
        assert coco_dict["annotations"][2]["category_id"] == 1
        assert coco_dict["annotations"][2]["area"] == 12483
        assert coco_dict["annotations"][2]["bbox"] == [340, 204, 73, 171]

        assert {p.name for p in Path(output_dir).glob("*.png")} == {im["file_name"] for im in coco_dict["images"]}

    @pytest.mark.parametrize(
        "degenerate_annotation",
        [
            CocoAnnotation(segmentation=[[20, 20, 21, 20, 20.5, 21]], category_id=1, category_name="car"),
            CocoAnnotation(bbox=[20, 20, 0, 5], category_id=1, category_name="car"),
        ],
        ids=["sub-pixel polygon", "zero-width bbox"],
    )
    def test_process_coco_annotations_skips_zero_area(self, degenerate_annotation: CocoAnnotation) -> None:
        """A zero-area annotation is skipped instead of stopping the slicing."""
        annotation = CocoAnnotation(bbox=[10, 10, 30, 30], category_id=1, category_name="car")

        sliced = process_coco_annotations([annotation, degenerate_annotation], [0, 0, 50, 50], min_area_ratio=0.1)

        assert [sliced_annotation.bbox for sliced_annotation in sliced] == [[10, 10, 30, 30]]

    def test_shift_bboxes(self) -> None:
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

    def test_shift_bboxes_empty(self) -> None:
        """Empty box batches keep their type, (0, 4) shape, and dtype instead of failing or flattening."""
        import torch

        assert shift_bboxes([], [10, 20]) == []

        for np_dtype in (np.float32, np.int64):
            empty_np = np.empty((0, 4), dtype=np_dtype)
            shifted_np = shift_bboxes(empty_np, [10, 20])
            assert isinstance(shifted_np, np.ndarray)
            assert shifted_np.shape == (0, 4)
            assert shifted_np.dtype == np_dtype

        for torch_dtype in (torch.float32, torch.int64):
            empty_torch = torch.empty((0, 4), dtype=torch_dtype)
            shifted_torch = shift_bboxes(empty_torch, [10, 20])
            assert isinstance(shifted_torch, torch.Tensor)
            assert shifted_torch.shape == (0, 4)
            assert shifted_torch.dtype == torch_dtype
            combined = torch.cat([shifted_torch, torch.tensor([[11, 22, 13, 24]], dtype=torch_dtype)], dim=0)
            assert combined.shape == (1, 4)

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
    def test_slice_file_suffix(self, image: str | np.ndarray, out_ext: str | None, expected: str) -> None:
        """Exported slices keep the extension chosen before slicing switched to an array."""
        assert _slice_file_suffix(image, out_ext) == expected

    def test_slice_file_suffix_inherits_a_lossless_source_extension(self, tmp_path: Path) -> None:
        """An open PIL image is the only input carrying a filename, and a lossless one is kept."""
        bmp_path = tmp_path / "source.bmp"
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(bmp_path)

        with Image.open(bmp_path) as image:
            assert _slice_file_suffix(image) == ".bmp"

    def test_slice_image_from_path_matches_array_input(self) -> None:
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

    def test_shift_masks(self) -> None:
        """Test shifting mask arrays."""
        masks = np.zeros((3, 30, 30), dtype=bool)
        shift_x = 10
        shift_y = 20
        full_shape = [720, 1280]
        shifted_masks = shift_masks(masks=masks, offset=[shift_x, shift_y], full_shape=full_shape)
        assert shifted_masks.shape == (3, 720, 1280)
        assert isinstance(shifted_masks, np.ndarray)

    def test_shift_masks_moves_the_mask_pixels(self) -> None:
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

    def test_shift_masks_empty_batch(self) -> None:
        """A tile without detections still has a batch dimension."""
        shifted = shift_masks(np.empty((0, 8, 12), dtype=bool), [3, 4], [20, 30])
        assert shifted.shape == (0, 20, 30)
        assert shifted.dtype == np.bool_

    @pytest.mark.parametrize("offset", [(2, 1), (-2, -1), (7, 5), (-7, -5)])
    def test_shift_masks_clips_to_image(self, offset: tuple[int, int]) -> None:
        """Only pixels inside the destination image should survive translation."""
        masks = np.eye(5, 7, dtype=bool)[None, :, :]
        shifted = shift_masks(masks, offset, [5, 7])
        x, y = offset
        expected = np.zeros_like(masks)
        for i in range(5):
            if 0 <= i + y < 5 and 0 <= i + x < 7:
                expected[0, i + y, i + x] = True
        np.testing.assert_array_equal(shifted, expected)

    def test_shift_masks_float_offset_and_list_input(self) -> None:
        """Float offsets and shapes and a list of 2D masks give the same result as int inputs."""
        masks = np.eye(5, 7, dtype=bool)[None, :, :]
        expected = shift_masks(masks, [3, 2], [20, 30])
        shifted = shift_masks([masks[0]], [3.0, 2.0], [20.0, 30.0])
        assert shifted.shape == (1, 20, 30)
        np.testing.assert_array_equal(shifted, expected)

    def test_slice_image_empty_annotations(self, tmp_path: Path) -> None:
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
