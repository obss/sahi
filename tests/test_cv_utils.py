"""Tests for computer vision utility functions."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PIL import Image

from sahi.utils.cv import (
    IMAGE_EXTENSIONS_LOSSY,
    Colors,
    _to_hwc,
    apply_color_mask,
    convert_image_to,
    crop_object_predictions,
    get_bbox_from_bool_mask,
    get_bbox_from_coco_segmentation,
    get_bool_mask_from_coco_segmentation,
    get_coco_segmentation_from_bool_mask,
    get_coco_segmentation_from_obb_points,
    get_video_reader,
    ipython_display,
    normalize_numpy_image,
    read_image,
    read_image_as_pil,
    read_image_size,
    read_large_image,
    rgb_to_bgr,
    select_random_color,
    visualize_object_predictions,
    visualize_prediction,
    yolo_bbox_to_voc_bbox,
)
from sahi.utils.shapely import ShapelyAnnotation

LOCAL_IMAGES = [
    "tests/data/coco_utils/terrain1.jpg",
    "tests/data/coco_utils/terrain2.png",
    "tests/data/coco_utils/terrain2_gray.png",
    "tests/data/small-vehicles1.jpeg",
]

_PIXELS = np.random.default_rng(3).integers(0, 256, (37, 53, 3), dtype=np.uint8)

# One entry per mode and container the array decode has to agree with PIL on. The
# deep ones are the reason the header is read first: their dtype only shows up
# after a full decode, which is the cost this is all trying to avoid.
DECODER_FIXTURES = {
    "rgb.jpg": lambda: Image.fromarray(_PIXELS),
    "gray.jpg": lambda: Image.fromarray(_PIXELS[..., 0]),
    "cmyk.jpg": lambda: Image.fromarray(_PIXELS).convert("CMYK"),
    "rgb.png": lambda: Image.fromarray(_PIXELS),
    "rgba.png": lambda: Image.fromarray(np.dstack([_PIXELS, _PIXELS[..., :1]])),
    "palette.png": lambda: Image.fromarray(_PIXELS).convert("P", palette=Image.Palette.ADAPTIVE),
    "luma_alpha.png": lambda: Image.fromarray(_PIXELS[..., 0]).convert("LA"),
    "bilevel.png": lambda: Image.fromarray(_PIXELS[..., 0] > 127),
    "deep.png": lambda: Image.fromarray(_PIXELS[..., 0].astype(np.uint16) * 257),
    "rgb.bmp": lambda: Image.fromarray(_PIXELS),
    "rgb.webp": lambda: Image.fromarray(_PIXELS),
    "rgb.tif": lambda: Image.fromarray(_PIXELS),
    "deep.tif": lambda: Image.fromarray(_PIXELS[..., 0].astype(np.uint16) * 257),
}


def assert_decode_parity(image_path: str | Path, exif_fix: bool = True) -> None:
    """The array decode must give the pixels the PIL decode would have given."""
    from_pil = np.asarray(read_image_as_pil(str(image_path), exif_fix=exif_fix))
    as_arr = read_image_as_pil(str(image_path), exif_fix=exif_fix, return_arr=True)

    assert as_arr.dtype == from_pil.dtype
    assert as_arr.shape == from_pil.shape
    # decoders may round a lossy sample differently; a channel swap would be off by far more
    tolerance = 1 if Path(str(image_path)).suffix in IMAGE_EXTENSIONS_LOSSY else 0
    assert np.abs(as_arr.astype(int) - from_pil.astype(int)).max() <= tolerance


@pytest.mark.parametrize("name", ["deep.png", "deep.tif", "deep_big_endian.tif"])
@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        # one 16-bit level is 1/256 of an 8-bit one, clipping at 255 would turn most of these white
        pytest.param([0, 255, 256, 32768, 65535], [0, 0, 1, 128, 255], id="16-bit"),
        # 8-bit data stored in 16-bit samples has nothing to scale
        pytest.param([0, 1, 100, 200, 255], [0, 1, 100, 200, 255], id="8-bit-values"),
    ],
)
def test_read_16_bit_grayscale(tmp_path: Path, name: str, samples: list, expected: list) -> None:
    """16-bit grayscale keeps its gray levels, from a path and from an opened image."""
    image_path = tmp_path / name
    dtype = ">u2" if "big_endian" in name else "<u2"
    Image.fromarray(np.array([samples], dtype=dtype)).save(image_path)

    for image in (str(image_path), Image.open(image_path)):
        for return_arr in (False, True):
            rgb = np.asarray(read_image_as_pil(image, return_arr=return_arr))
            assert rgb.dtype == np.uint8
            assert rgb[0].tolist() == [[value] * 3 for value in expected]


def test_colors() -> None:
    colors = Colors()
    assert colors.hex_to_rgb("#FF3838") == (255, 56, 56)
    assert colors(0) == (255, 56, 56)
    assert colors(20, bgr=True) == (56, 56, 255)
    assert select_random_color() in [list(color) for color in colors.palette] + [
        [0, 255, 0],
        [0, 0, 255],
        [255, 0, 0],
        [0, 255, 255],
        [255, 255, 0],
        [255, 0, 255],
        [80, 70, 180],
        [250, 80, 190],
        [245, 145, 50],
        [70, 150, 250],
        [50, 190, 190],
    ]


def test_small_array_helpers() -> None:
    np.testing.assert_array_equal(
        apply_color_mask(np.array([[0, 1]], dtype=np.uint8), (255, 0, 0)),
        np.array([[[0, 0, 0], [255, 0, 0]]], dtype=np.uint8),
    )
    # an all black image keeps finite zeros
    np.testing.assert_array_equal(normalize_numpy_image(np.zeros((2, 2, 3), dtype=np.uint8)), np.zeros((2, 2, 3)))
    assert normalize_numpy_image(np.array([2, 4])).tolist() == [0.5, 1.0]
    assert yolo_bbox_to_voc_bbox([0.5, 0.5, 0.2, 0.4], 100, 50) == pytest.approx([40, 15, 60, 35])

    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert get_coco_segmentation_from_obb_points(points) == [[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]]
    assert get_coco_segmentation_from_obb_points(np.zeros((0, 4, 2))) == []

    chw = np.zeros((3, 5, 7), dtype=np.uint8)
    assert _to_hwc(chw).shape == (5, 7, 3)
    assert read_image_size(chw) == (7, 5)
    for dtype in (np.uint8, np.float64, np.int32):
        rgb = np.arange(2 * 2 * 3, dtype=dtype).reshape(2, 2, 3)
        np.testing.assert_array_equal(rgb_to_bgr(rgb), rgb[:, :, ::-1])


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        pytest.param((10, 10), [], id="empty"),
        pytest.param((1, 5), [[0, 0, 0, 1, 5, 1, 5, 0]], id="one-row"),
        pytest.param((5, 1), [[0, 0, 0, 5, 1, 5, 1, 0]], id="one-column"),
        pytest.param((1, 1), [[0, 0, 0, 1, 1, 1, 1, 0]], id="one-pixel"),
        pytest.param((1, 1, 5), [[0, 0, 0, 1, 5, 1, 5, 0]], id="batch-axis"),
        pytest.param((1, 5, 1), [[0, 0, 0, 5, 1, 5, 1, 0]], id="batch-and-channel-axes"),
        pytest.param((3, 4, 1), [[0, 0, 0, 3, 4, 3, 4, 0]], id="channel-axis"),
    ],
)
def test_get_coco_segmentation_from_bool_mask(shape: tuple, expected: list) -> None:
    """Batch and channel axes are squeezed, a one row or one column mask stays 2D."""
    mask = np.zeros(shape, dtype=bool) if not expected else np.ones(shape, dtype=bool)
    assert get_coco_segmentation_from_bool_mask(mask) == expected


def test_get_coco_segmentation_from_bool_mask_follows_pixel_edges() -> None:
    """The polygon of a mask has the bbox and area of the mask, as COCO reads polygons."""
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:6, 1:5] = True  # 4x4 pixels, x 1..4 and y 2..5
    segmentation = get_coco_segmentation_from_bool_mask(mask)
    assert get_bbox_from_coco_segmentation(segmentation) == [1, 2, 5, 6]
    assert ShapelyAnnotation.from_coco_segmentation(segmentation).area == 16

    # thin parts and single pixels are kept instead of collapsing to a line or a point
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 2] = True
    assert get_coco_segmentation_from_bool_mask(mask) == [[2, 1, 2, 2, 3, 2, 3, 1]]

    # two blobs give two polygons
    mask = np.zeros((10, 20), dtype=bool)
    mask[1:4, 1:4] = True
    mask[5:8, 5:8] = True
    assert len(get_coco_segmentation_from_bool_mask(mask)) == 2
    assert get_bbox_from_coco_segmentation([]) is None


@pytest.mark.parametrize(
    ("segmentation", "width", "height", "expected_rows", "expected_cols"),
    [
        # the square from 1 to 3 covers the pixels whose centers are inside it, like pycocotools
        pytest.param([[1, 1, 3, 1, 3, 3, 1, 3]], 5, 4, slice(1, 3), slice(1, 3), id="square"),
        # two adjacent polygons toggle the shared edge twice, so no gap appears
        pytest.param(
            [[1, 1, 3, 1, 3, 4, 1, 4], [3, 1, 6, 1, 6, 4, 3, 4]], 8, 5, slice(1, 4), slice(1, 6), id="shared-edge"
        ),
        pytest.param([[1, 1, 3, 1]], 5, 4, slice(0, 0), slice(0, 0), id="too-few-points"),
        pytest.param([[1, 1, 3, 1, 3, 3]], 0, 4, slice(0, 0), slice(0, 0), id="zero-width"),
        pytest.param([[20, 20, 30, 20, 30, 30]], 5, 4, slice(0, 0), slice(0, 0), id="outside-the-image"),
    ],
)
def test_get_bool_mask_from_coco_segmentation(
    segmentation: list, width: int, height: int, expected_rows: slice, expected_cols: slice
) -> None:
    expected = np.zeros((height, width), dtype=bool)
    expected[expected_rows, expected_cols] = True
    result = get_bool_mask_from_coco_segmentation(segmentation, width=width, height=height)
    assert result.dtype == bool
    np.testing.assert_array_equal(result, expected)


def test_bool_mask_vertices_on_pixel_centers() -> None:
    """Include the first row center of each edge and exclude the last, in either direction."""
    triangle = [1.5, 1.5, 5.5, 1.5, 1.5, 5.5]
    expected = np.zeros((7, 8), dtype=bool)
    expected[1:5, 1:5] = np.tri(4, dtype=bool)[::-1]
    result = get_bool_mask_from_coco_segmentation([triangle], width=8, height=7)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("seed", range(5))
def test_bool_mask_coco_segmentation_round_trip(seed: int) -> None:
    """Converting a mask to polygons and back gives the same mask, holes and diagonal steps included."""
    rng = np.random.default_rng(seed)
    mask = rng.random((23, 31)) < 0.5
    segmentation = get_coco_segmentation_from_bool_mask(mask)
    result = get_bool_mask_from_coco_segmentation(segmentation, width=31, height=23)
    np.testing.assert_array_equal(result, mask)


@pytest.mark.parametrize(
    ("rows", "cols", "expected"),
    [
        (slice(1, 3), slice(1, 3), [1, 1, 2, 2]),
        # a mask that is one pixel wide or tall is not empty, so it still has a bounding box
        (slice(3, 4), slice(2, 8), [2, 3, 7, 3]),
        (slice(2, 8), slice(3, 4), [3, 2, 3, 7]),
        (slice(3, 4), slice(3, 4), [3, 3, 3, 3]),
        (slice(0, 0), slice(0, 0), None),
    ],
)
def test_get_bbox_from_bool_mask(rows: slice, cols: slice, expected: list | None) -> None:
    mask = np.zeros((10, 10), dtype=bool)
    mask[rows, cols] = True
    assert get_bbox_from_bool_mask(mask) == expected
    assert bool(get_coco_segmentation_from_bool_mask(mask)) == (expected is not None)


@pytest.mark.parametrize("image_path", LOCAL_IMAGES)
def test_read_local_images(image_path: str) -> None:
    """Header size, array decode, PIL decode and read_image agree on the test images."""
    assert read_image_size(image_path) == read_image_as_pil(image_path).size
    assert read_image_size(Path(image_path)) == read_image_size(read_image_as_pil(image_path))
    assert_decode_parity(image_path)
    np.testing.assert_array_equal(read_image(image_path), read_image_as_pil(Path(image_path), return_arr=True))


@pytest.mark.parametrize("mode", ["RGBA", "L", "LA", "P", "CMYK"])
@pytest.mark.parametrize("return_arr", [True, False])
def test_read_image_as_pil_reads_opened_image_like_its_path(tmp_path: Path, mode: str, return_arr: bool) -> None:
    """An opened image in another mode gives the same RGB pixels as its file path."""
    image_path = tmp_path / "image.tif"
    pixels = (np.arange(6 * 8 * 3) % 251).astype(np.uint8).reshape(6, 8, 3)
    Image.fromarray(pixels).convert(mode).save(image_path)
    from_path = np.asarray(read_image_as_pil(str(image_path)))

    with Image.open(image_path) as image:
        from_image = np.asarray(read_image_as_pil(image, return_arr=return_arr))

    assert from_image.shape == (6, 8, 3)
    np.testing.assert_array_equal(from_image, from_path)


@pytest.mark.parametrize("layout", ["HW", "HW1", "RGBA"])
@pytest.mark.parametrize("return_arr", [True, False])
def test_read_image_as_pil_reads_grayscale_and_rgba_arrays_as_rgb(layout: str, return_arr: bool) -> None:
    """A grayscale or RGBA array gives the RGB pixels of the image in that mode."""
    pixels = (np.arange(6 * 8 * 3) % 251).astype(np.uint8).reshape(6, 8, 3)
    if layout == "RGBA":
        array = np.dstack([pixels, np.full((6, 8), 255, dtype=np.uint8)])
        expected = pixels
    else:
        gray = pixels[:, :, 0]
        array = gray if layout == "HW" else gray[:, :, np.newaxis]
        expected = np.repeat(gray[:, :, np.newaxis], 3, axis=2)

    result = np.asarray(read_image_as_pil(array, return_arr=return_arr))

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("name", list(DECODER_FIXTURES))
@pytest.mark.parametrize("exif_fix", [True, False])
def test_array_decode_matches_pil_decode_per_mode(tmp_path: Path, name: str, exif_fix: bool) -> None:
    """Every mode and container either decodes identically or falls back to PIL."""
    image_path = tmp_path / name
    DECODER_FIXTURES[name]().save(image_path)
    assert_decode_parity(image_path, exif_fix=exif_fix)


@pytest.mark.parametrize("suffix", [".jpg", ".tif"])
@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("exif_fix", [True, False])
def test_array_decode_matches_pil_decode_per_orientation(
    tmp_path: Path, suffix: str, orientation: int, exif_fix: bool
) -> None:
    """Both decoders land on the same pixels for every EXIF orientation, and the header size agrees."""
    image_path = tmp_path / f"rotated{suffix}"
    image = Image.fromarray(_PIXELS)
    exif = image.getexif()
    exif[0x0112] = orientation
    image.save(image_path, exif=exif)

    assert_decode_parity(image_path, exif_fix=exif_fix)
    # a quarter turn swaps the reported width and height
    assert read_image_size(image_path, exif_fix=exif_fix) == read_image_as_pil(image_path, exif_fix=exif_fix).size


@pytest.mark.parametrize("frame_skip_interval", [0, 1, 3])
def test_get_video_reader_frame_skip(tmp_path: Path, frame_skip_interval: int) -> None:
    source, fps, source_frames = tmp_path / "source.mp4", 30.0, 61
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter.fourcc(*"mp4v"), fps, (64, 64))
    for i in range(source_frames):
        writer.write(np.full((64, 64, 3), i, dtype=np.uint8))
    writer.release()
    save_dir = tmp_path / "export"
    save_dir.mkdir()

    frames, video_writer, _, num_frames = get_video_reader(str(source), str(save_dir), frame_skip_interval, True)
    assert video_writer is not None
    for frame in frames:
        video_writer.write(np.asarray(frame))
        num_frames -= 1
    video_writer.release()
    assert num_frames == 0

    exported = cv2.VideoCapture(str(save_dir / "source.mp4"))
    assert exported.get(cv2.CAP_PROP_FPS) == pytest.approx(fps / (frame_skip_interval + 1))
    exported.release()


@pytest.mark.parametrize("frame_skip_interval", [0, 2])
def test_get_video_reader_does_not_seek(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frame_skip_interval: int
) -> None:
    """A seek decodes again from a keyframe, so the reader steps over skipped frames instead."""
    source = str(tmp_path / "source.mp4")
    writer = cv2.VideoWriter(source, cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (64, 64))
    for i in range(12):
        writer.write(np.full((64, 64, 3), i * 20, dtype=np.uint8))
    writer.release()

    capture = MagicMock(wraps=cv2.VideoCapture(source))
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    frames = [np.asarray(frame).mean() for frame in get_video_reader(source, str(tmp_path), frame_skip_interval)[0]]

    capture.set.assert_not_called()
    # frames are 20 grey levels apart, compression moves them by a few
    assert frames == pytest.approx([i * 20 for i in range(12)][frame_skip_interval :: frame_skip_interval + 1], abs=9)


def test_visualize_mask_matches_full_image_blend() -> None:
    """Blending only the mask's box gives the same pixels as blending the whole image."""
    from sahi.prediction import ObjectPrediction

    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    prediction = ObjectPrediction(
        segmentation=[[30, 20, 90, 25, 95, 50, 80, 70, 35, 60]], category_id=0, score=0.9, full_shape=[120, 160]
    )
    color = (255, 0, 0)

    result = visualize_object_predictions(image, [prediction], color=color, hide_labels=True, rect_th=1)["image"]
    assert prediction.mask is not None

    expected = cv2.addWeighted(image, 1, apply_color_mask(prediction.mask.bool_mask, color), 0.6, 0)
    x1, y1, x2, y2 = (int(v) for v in prediction.bbox.to_xyxy())
    outside_box = np.ones(image.shape[:2], dtype=bool)
    outside_box[max(y1 - 1, 0) : y2 + 2, max(x1 - 1, 0) : x2 + 2] = False
    np.testing.assert_array_equal(result[outside_box], image[outside_box])
    inside_mask = prediction.mask.bool_mask.copy()
    inside_mask[y1 - 1 : y1 + 2, :] = inside_mask[y2 - 1 : y2 + 2, :] = False
    inside_mask[:, x1 - 1 : x1 + 2] = inside_mask[:, x2 - 1 : x2 + 2] = False
    np.testing.assert_array_equal(result[inside_mask], expected[inside_mask])


@pytest.fixture(params=[False, True], ids=["posix", "windows"])
def emulate_windows(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    """OpenCV can't open non-ASCII paths on Windows, so there the files go through numpy buffers."""
    from sahi.utils import cv

    if request.param:
        monkeypatch.setattr(cv, "_is_non_ascii_windows_path", lambda path: not str(path).isascii())
    return request.param


@pytest.mark.parametrize("folder_name", ["visuals", "r\u00e9sultats", "\u7d50\u679c"])
def test_visuals_and_crops_round_trip(tmp_path: Path, emulate_windows: bool, folder_name: str) -> None:
    """Visuals and crops are written and read back, also where OpenCV can't open the path."""
    from sahi.prediction import ObjectPrediction

    image = np.full((60, 80, 3), 90, dtype=np.uint8)
    predictions = [
        ObjectPrediction(bbox=[10, 10, 40, 40], category_id=0, category_name="car", full_shape=[60, 80]),
        ObjectPrediction(bbox=[0, 0, 20, 30], category_id=3, category_name="bus", score=0.5, full_shape=[60, 80]),
    ]
    output_dir = tmp_path / folder_name

    visualize_object_predictions(image, predictions, output_dir=str(output_dir), file_name="caf\u00e9")
    assert [path.name for path in output_dir.iterdir()] == ["caf\u00e9.png"]
    visual_path = str(output_dir / "caf\u00e9.png")
    assert read_image(visual_path).shape == image.shape
    assert read_large_image(visual_path)[0].shape == image.shape

    crop_object_predictions(image, predictions, output_dir=str(output_dir / "crops"), file_name="crop")
    crops = sorted(path.name for path in (output_dir / "crops").iterdir())
    assert crops == ["crop_box0_class0.png", "crop_box1_class3.png"]
    assert read_image(str(output_dir / "crops" / crops[1])).shape == (30, 20, 3)


@pytest.mark.parametrize("folder_name", ["images", "r\u00e9sultats"])
def test_convert_and_raw_file_io(tmp_path: Path, emulate_windows: bool, folder_name: str) -> None:
    """convert_image_to writes next to the source, and the raw readers and writers report failures."""
    from sahi.utils import cv

    image = np.full((60, 80, 3), 90, dtype=np.uint8)
    output_dir = tmp_path / folder_name
    output_dir.mkdir()
    source = str(output_dir / "caf\u00e9.png")
    assert cv._imwrite(source, image)

    convert_image_to(source, extension="jpg")
    convert_image_to(source, extension="png", grayscale=True)
    assert read_image_size(str(output_dir / "caf\u00e9.jpg")) == (80, 60)
    gray = cv._imread(str(output_dir / "caf\u00e9_gray.png"), cv2.IMREAD_UNCHANGED)
    assert gray is not None
    assert gray.shape == (60, 80)

    # missing and empty files read as None, and writing into a missing folder fails
    (output_dir / "empty.png").touch()
    assert cv._imread(str(output_dir / "missing.png")) is None
    assert cv._imread(str(output_dir / "empty.png")) is None
    assert not cv._imwrite(str(output_dir / "missing" / "caf\u00e9.png"), image)


def test_read_image_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files OpenCV can't decode go to PIL, and files neither reads go to skimage."""
    import skimage.io

    from sahi.utils import cv

    image_path = str(tmp_path / "image.png")
    Image.fromarray(_PIXELS).save(image_path)

    # OpenCV returns None or raises over its pixel cap, so the array comes from PIL
    for imread in (lambda *args: None, MagicMock(side_effect=cv2.error("too large"))):
        with monkeypatch.context() as patch:
            patch.setattr(cv, "_imread", imread)
            np.testing.assert_array_equal(read_image_as_pil(image_path, return_arr=True), _PIXELS)
            array, used_cv2 = read_large_image(image_path)
            assert not used_cv2
            np.testing.assert_array_equal(array, _PIXELS)

    # a header PIL can't read: the size comes from a full decode, and the pixels from skimage
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    monkeypatch.setattr(skimage.io, "imread", lambda path: _PIXELS)
    assert read_image_size(str(broken)) == (53, 37)
    np.testing.assert_array_equal(read_image_as_pil(str(broken), return_arr=True), _PIXELS)

    # 16-bit samples from skimage keep their high byte, e.g. a satellite TIFF with four bands
    monkeypatch.setattr(skimage.io, "imread", lambda path: _PIXELS.astype(np.uint16) * 256 + 7)
    np.testing.assert_array_equal(read_image_as_pil(str(broken), return_arr=True), _PIXELS)
    with monkeypatch.context() as patch:
        patch.setattr(cv, "_imread", lambda *args: None)
        np.testing.assert_array_equal(read_large_image(image_path)[0], _PIXELS)

    # without skimage both readers say what to install
    monkeypatch.setitem(sys.modules, "skimage.io", None)
    monkeypatch.setattr(cv, "_imread", lambda *args: None)
    with pytest.raises(ImportError, match="scikit-image"):
        read_large_image(image_path)
    with pytest.raises(ImportError, match="scikit-image"):
        read_image_as_pil(str(broken))

    with pytest.raises(FileNotFoundError):
        read_image_size(str(tmp_path / "missing.png"))
    with pytest.raises(TypeError, match="pillow"):
        read_image_as_pil(5)  # ty: ignore[no-matching-overload]


def test_visualize_prediction(tmp_path: Path) -> None:
    """The box and mask visual API draws, exports, and skips masks without a color."""
    image = np.zeros((60, 80, 3), dtype=np.uint8)
    boxes = [[10, 10, 40, 40], [0, 0, 20, 20]]
    mask = np.zeros((60, 80), dtype=np.uint8)
    mask[10:40, 10:40] = 1

    result = visualize_prediction(image, boxes, ["0", "1"], masks=[mask], color=(255, 0, 0), output_dir=str(tmp_path))
    assert (tmp_path / "prediction_visual.png").is_file()
    assert result["image"][20, 20, 0] > 0
    assert image.max() == 0

    # without a color the masks are skipped and each class gets its own color
    result = visualize_prediction(image, boxes, ["0", "1"], masks=[mask], hide_labels=True)
    assert result["image"][30, 30].tolist() == [0, 0, 0]
    assert result["image"][10, 25].tolist() == list(Colors()(0))


@pytest.mark.parametrize("hide_labels", [False, True])
def test_visualize_obb_predictions(hide_labels: bool, tmp_path: Path) -> None:
    """A four point polygon is drawn as an oriented box, its label below the lowest corner."""
    from sahi.prediction import ObjectPrediction

    image = np.zeros((60, 80, 3), dtype=np.uint8)
    # one polygon near the top edge, so its label goes inside
    predictions = [
        ObjectPrediction(segmentation=[[30, 2, 50, 4, 48, 8, 28, 6]], category_id=1, score=0.9, full_shape=[60, 80]),
        ObjectPrediction(segmentation=[[30, 20, 50, 30, 40, 50, 20, 40]], category_id=2, full_shape=[60, 80]),
    ]
    result = visualize_object_predictions(
        image, predictions, color=(0, 255, 0), hide_labels=hide_labels, output_dir=str(tmp_path), export_format="jpg"
    )
    assert result["image"][20, 30].tolist() == [0, 255, 0]
    assert (tmp_path / "prediction_visual.jpg").is_file()


def test_get_video_reader_view_visual(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The viewer steps with the d, a, g and f keys and quits on Esc."""
    source = str(tmp_path / "source.mp4")
    writer = cv2.VideoWriter(source, cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (32, 32))
    for i in range(30):
        writer.write(np.full((32, 32, 3), i, dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda *args: None)

    keys = iter([-1, 103, 102, 97, 100])
    monkeypatch.setattr(cv2, "waitKey", lambda delay: next(keys, -1))
    frames, video_writer, file_name, num_frames = get_video_reader(source, str(tmp_path), 0, view_visual=True)
    assert (video_writer, file_name, num_frames) == (None, "source.mp4", 30)
    # frames 0, 21 after g, 2 after f, 0 after a, then d jumps past the end; frame i has grey level i
    assert [float(np.asarray(frame).mean()) for frame in frames] == pytest.approx([0, 21, 2, 0], abs=3)

    monkeypatch.setattr(cv2, "waitKey", lambda delay: 27)
    with pytest.raises(SystemExit):
        next(get_video_reader(source, str(tmp_path), 0, view_visual=True)[0])


def test_ipython_display(monkeypatch: pytest.MonkeyPatch) -> None:
    display = pytest.importorskip("IPython.display")
    shown = []
    monkeypatch.setattr(display, "display", shown.append)
    ipython_display(np.zeros((4, 4, 3), dtype=np.uint8))
    assert len(shown) == 1


def test_cmyk_jpeg_reads_the_same_as_pil(tmp_path: Path) -> None:
    """OpenCV converts CMYK to RGB with other rounding, so these go through Pillow."""
    rng = np.random.default_rng(0)
    path = str(tmp_path / "cmyk.jpg")
    Image.fromarray(rng.integers(0, 255, (40, 60, 4), dtype=np.uint8), mode="CMYK").save(path)

    np.testing.assert_array_equal(read_image_as_pil(path, return_arr=True), np.asarray(read_image_as_pil(path)))


def test_xmp_orientation_is_applied_to_arrays(tmp_path: Path) -> None:
    """Pillow reads the orientation from XMP when EXIF has none, the array path must agree."""
    from PIL import PngImagePlugin

    path = str(tmp_path / "xmp.png")
    info = PngImagePlugin.PngInfo()
    info.add_itxt(
        "XML:com.adobe.xmp",
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:tiff="http://ns.adobe.com/tiff/1.0/" tiff:Orientation="6"/>'
        "</rdf:RDF></x:xmpmeta>",
    )
    Image.new("RGB", (60, 40), (200, 30, 30)).save(path, pnginfo=info)

    image_arr = read_image_as_pil(path, return_arr=True)
    assert image_arr.shape == (60, 40, 3)
    np.testing.assert_array_equal(image_arr, np.asarray(read_image_as_pil(path)))


def test_read_image_as_pil_downloads_an_image_url() -> None:
    """Images given as an http URL are downloaded with the standard library."""
    import functools
    import http.server
    import socketserver
    import threading

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    class LocalServer(http.server.ThreadingHTTPServer):
        def server_bind(self) -> None:
            # HTTPServer looks up the host name here, which can take 30 seconds on macOS.
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    handler = functools.partial(QuietHandler, directory="tests/data/coco_utils")
    server = LocalServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/terrain1.jpg"
        image = read_image_as_pil(url)
        assert read_image_size(url) == image.size
    finally:
        server.shutdown()
        server.server_close()

    expected = read_image_as_pil("tests/data/coco_utils/terrain1.jpg")
    assert image.size == expected.size
    np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
