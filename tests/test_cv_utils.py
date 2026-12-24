"""Tests for computer vision utility functions."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image

from sahi.utils.cv import (
    IMAGE_EXTENSIONS_LOSSY,
    Colors,
    apply_color_mask,
    get_bbox_from_bool_mask,
    get_bbox_from_coco_segmentation,
    get_bool_mask_from_coco_segmentation,
    get_coco_segmentation_from_bool_mask,
    get_coco_segmentation_from_obb_points,
    get_video_reader,
    normalize_numpy_image,
    read_image,
    read_image_as_pil,
    read_image_size,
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


class TestCvUtils:
    """Test cases for CV utility functions."""

    def test_hex_to_rgb(self) -> None:
        """Test hex to RGB color conversion."""
        colors = Colors()
        assert colors.hex_to_rgb("#FF3838") == (255, 56, 56)

    def test_hex_to_rgb_retrieve(self) -> None:
        """Test Colors class color retrieval."""
        colors = Colors()
        assert colors(0) == (255, 56, 56)

    @patch("sahi.utils.cv.cv2.cvtColor")
    @patch("sahi.utils.cv.cv2.imread")
    def test_read_image(self, mock_imread: MagicMock, mock_cvtColor: MagicMock) -> None:
        """Test image reading with mocked cv2."""
        fake_image = "test.jpg"
        fake_image_val = np.array([[[10, 20, 30]]], dtype=np.uint8)
        fake_image_rbg_val = np.array([[[10, 20, 30]]], dtype=np.uint8)
        mock_imread.return_value = fake_image_val
        mock_cvtColor.return_value = fake_image_rbg_val

        result = read_image(fake_image)

        # mock_cv2.assert_called_once_with(fake_image)
        mock_imread.assert_called_once_with(fake_image)
        np.testing.assert_array_equal(result, fake_image_rbg_val)

    def test_apply_color_mask(self) -> None:
        """Test applying color mask to image."""
        image = np.array([[0, 1]], dtype=np.uint8)
        color = (255, 0, 0)

        expected_output = np.array([[[0, 0, 0], [255, 0, 0]]], dtype=np.uint8)

        result = apply_color_mask(image, color)

        np.testing.assert_array_equal(result, expected_output)

    def test_normalize_black_image(self) -> None:
        """Normalizing an all-black image should keep finite zeros."""
        image = np.zeros((2, 2, 3), dtype=np.uint8)

        result = normalize_numpy_image(image)

        np.testing.assert_array_equal(result, np.zeros_like(image))

    def test_get_coco_segmentation_from_bool_mask_simple(self) -> None:
        """Test COCO segmentation from empty boolean mask."""
        mask = np.zeros((10, 10), dtype=bool)
        result = get_coco_segmentation_from_bool_mask(mask)
        assert result == []

    def test_get_coco_segmentation_from_bool_mask_polygon(self) -> None:
        """Test COCO segmentation from boolean mask with polygons."""
        mask = np.zeros((10, 20), dtype=bool)
        mask[1:4, 1:4] = True
        mask[5:8, 5:8] = True
        result = get_coco_segmentation_from_bool_mask(mask)
        assert len(result) == 2

    @pytest.mark.parametrize(
        ("shape", "height", "width"),
        [
            ((1, 5), 1, 5),
            ((5, 1), 5, 1),
            ((1, 1), 1, 1),
            ((1, 1, 5), 1, 5),
            ((1, 5, 1), 5, 1),
            ((3, 4, 1), 3, 4),
        ],
    )
    def test_get_coco_segmentation_from_bool_mask_keeps_2d(self, shape: tuple, height: int, width: int) -> None:
        """Batch and channel axes are squeezed, a one row or one column mask stays 2D."""
        mask = np.ones(shape, dtype=bool)
        assert get_coco_segmentation_from_bool_mask(mask) == [[0, 0, 0, height, width, height, width, 0]]

    def test_get_bool_mask_from_coco_segmentation(self) -> None:
        """Test boolean mask from COCO segmentation."""
        result = get_bool_mask_from_coco_segmentation([[1, 1, 3, 1, 3, 3, 1, 3]], width=5, height=4)
        assert result.dtype == bool
        assert result.shape == (4, 5)
        # the square from 1 to 3 covers the pixels whose centers are inside it, like pycocotools
        assert result.sum() == 4
        assert result[1:3, 1:3].all()

    def test_bool_mask_shared_crossings(self) -> None:
        """Two adjacent polygons toggle the shared edge twice, so no gap appears."""
        left: list[float] = [1, 1, 3, 1, 3, 4, 1, 4]
        right: list[float] = [3, 1, 6, 1, 6, 4, 3, 4]
        expected = np.zeros((5, 8), dtype=bool)
        expected[1:4, 1:6] = True
        result = get_bool_mask_from_coco_segmentation([left, right], width=8, height=5)
        np.testing.assert_array_equal(result, expected)

    def test_bool_mask_vertices_on_pixel_centers(self) -> None:
        """Include the first row center of each edge and exclude the last, in either direction."""
        triangle = [1.5, 1.5, 5.5, 1.5, 1.5, 5.5]
        expected = np.zeros((7, 8), dtype=bool)
        expected[1:5, 1:5] = np.tri(4, dtype=bool)[::-1]
        result = get_bool_mask_from_coco_segmentation([triangle], width=8, height=7)
        np.testing.assert_array_equal(result, expected)

    def test_coco_segmentation_from_bool_mask_follows_pixel_edges(self) -> None:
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

    @pytest.mark.parametrize("seed", range(5))
    def test_bool_mask_coco_segmentation_round_trip(self, seed: int) -> None:
        """Converting a mask to polygons and back gives the same mask, holes and diagonal steps included."""
        rng = np.random.default_rng(seed)
        mask = rng.random((23, 31)) < 0.5
        segmentation = get_coco_segmentation_from_bool_mask(mask)
        result = get_bool_mask_from_coco_segmentation(segmentation, width=31, height=23)
        np.testing.assert_array_equal(result, mask)

    def test_get_coco_segmentation_from_obb_points(self) -> None:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        assert get_coco_segmentation_from_obb_points(points) == [[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0]]
        assert get_coco_segmentation_from_obb_points(np.zeros((0, 4, 2))) == []

    def test_get_bbox_from_bool_mask(self) -> None:
        """Test bounding box extraction from boolean mask."""
        mask = np.array(
            [
                [False, False, False],
                [False, True, True],
                [False, True, True],
                [False, False, False],
            ]
        )
        expected_result = [1, 1, 2, 2]
        result = get_bbox_from_bool_mask(mask)
        assert result == expected_result

    @pytest.mark.parametrize(
        "rows, cols", [(slice(3, 4), slice(2, 8)), (slice(2, 8), slice(3, 4)), (slice(3, 4), slice(3, 4))]
    )
    def test_get_bbox_from_bool_mask_one_pixel_wide(self, rows: slice, cols: slice) -> None:
        """A mask that is one pixel wide or tall is not empty, so it still has a bounding box."""
        mask = np.zeros((10, 10), dtype=bool)
        mask[rows, cols] = True

        assert get_coco_segmentation_from_bool_mask(mask)
        assert get_bbox_from_bool_mask(mask) is not None

    @pytest.mark.parametrize("image_path", LOCAL_IMAGES)
    def test_read_image_size_matches_full_decode(self, image_path: str) -> None:
        """Reading the size from the header agrees with decoding the whole image."""
        assert read_image_size(image_path) == read_image_as_pil(image_path).size

    @pytest.mark.parametrize("image_format, suffix", [("JPEG", ".jpg"), ("TIFF", ".tif")])
    @pytest.mark.parametrize("exif_fix", [True, False])
    def test_read_image_size_honors_exif_orientation(
        self, tmp_path: Path, image_format: str, suffix: str, exif_fix: bool
    ) -> None:
        """An orientation tag that turns the image must swap the reported width and height."""
        image_path = tmp_path / f"rotated{suffix}"
        image = Image.fromarray(np.zeros((20, 40, 3), dtype=np.uint8))  # 40 wide, 20 tall
        exif = image.getexif()
        exif[0x0112] = 6  # rotate a quarter turn
        image.save(image_path, format=image_format, exif=exif)

        assert read_image_size(image_path, exif_fix=exif_fix) == read_image_as_pil(image_path, exif_fix=exif_fix).size

    @pytest.mark.parametrize("image_path", LOCAL_IMAGES)
    def test_read_image_as_pil_return_arr_matches_pil_decode(self, image_path: str) -> None:
        """Decoding straight to an array gives the same pixels as converting from PIL."""
        assert_decode_parity(image_path)

    @pytest.mark.parametrize("mode", ["RGBA", "L", "LA", "P", "CMYK"])
    @pytest.mark.parametrize("return_arr", [True, False])
    def test_read_image_as_pil_reads_opened_image_like_its_path(
        self, tmp_path: Path, mode: str, return_arr: bool
    ) -> None:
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
    def test_read_image_as_pil_reads_grayscale_and_rgba_arrays_as_rgb(self, layout: str, return_arr: bool) -> None:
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
    def test_array_decode_matches_pil_decode_per_mode(self, tmp_path: Path, name: str, exif_fix: bool) -> None:
        """Every mode and container either decodes identically or falls back to PIL."""
        image_path = tmp_path / name
        DECODER_FIXTURES[name]().save(image_path)
        assert_decode_parity(image_path, exif_fix=exif_fix)

    @pytest.mark.parametrize("suffix", [".jpg", ".tif"])
    @pytest.mark.parametrize("orientation", range(1, 9))
    @pytest.mark.parametrize("exif_fix", [True, False])
    def test_array_decode_matches_pil_decode_per_orientation(
        self, tmp_path: Path, suffix: str, orientation: int, exif_fix: bool
    ) -> None:
        """Both decoders must land on the same pixels for every EXIF orientation."""
        image_path = tmp_path / f"rotated{suffix}"
        image = Image.fromarray(_PIXELS)
        exif = image.getexif()
        exif[0x0112] = orientation
        image.save(image_path, exif=exif)

        assert_decode_parity(image_path, exif_fix=exif_fix)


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
    from sahi.utils.cv import apply_color_mask, visualize_object_predictions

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


@pytest.mark.parametrize("folder_name", ["r\u00e9sultats", "\u7d50\u679c"])
def test_visuals_are_written_to_and_read_from_non_ascii_paths(tmp_path: Path, folder_name: str) -> None:
    """Regression: OpenCV can't open non-ASCII paths on Windows, so nothing was saved there."""
    from sahi.prediction import ObjectPrediction
    from sahi.utils.cv import visualize_object_predictions

    image = np.full((60, 80, 3), 90, dtype=np.uint8)
    prediction = ObjectPrediction(bbox=[10, 10, 40, 40], category_id=0, category_name="car", full_shape=[60, 80])
    output_dir = tmp_path / folder_name

    visualize_object_predictions(image, [prediction], output_dir=str(output_dir), file_name="caf\u00e9")

    assert [path.name for path in output_dir.iterdir()] == ["caf\u00e9.png"]
    assert read_image(str(output_dir / "caf\u00e9.png")).shape == image.shape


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


@pytest.mark.parametrize("return_arr", [False, True])
@pytest.mark.parametrize("shape", [(4, 6), (4, 6, 3), (4, 6, 4)])
def test_read_image_as_pil_returns_rgb_from_the_skimage_fallback(
    tmp_path: Path, shape: tuple[int, ...], return_arr: bool
) -> None:
    """Pillow can't open float64 TIFFs, scikit-image reads them."""
    pytest.importorskip("skimage")
    tifffile = pytest.importorskip("tifffile")
    pixels = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
    path = str(tmp_path / "image.tif")
    tifffile.imwrite(path, pixels, photometric="minisblack" if len(shape) == 2 else "rgb")
    with pytest.raises(OSError, match="cannot identify image file"):
        Image.open(path)

    image = read_image_as_pil(path, return_arr=return_arr)

    expected = np.repeat(pixels[:, :, np.newaxis], 3, axis=2) if len(shape) == 2 else pixels[:, :, :3]
    np.testing.assert_array_equal(np.asarray(image), expected.astype(np.uint8))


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
    finally:
        server.shutdown()
        server.server_close()

    expected = read_image_as_pil("tests/data/coco_utils/terrain1.jpg")
    assert image.size == expected.size
    np.testing.assert_array_equal(np.asarray(image), np.asarray(expected))
