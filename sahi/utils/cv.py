"""Computer vision utilities for image processing and visualization."""

import copy
import os
import random
import time
import urllib.request
from collections.abc import Generator
from io import BytesIO
from typing import Literal, overload

import numpy as np
from PIL import Image, ImageOps, TiffImagePlugin

from sahi.logger import logger
from sahi.utils.file import Path
from sahi.utils.import_utils import get_opencv_conflict_message

try:
    import cv2
except Exception:
    # A 'cv2' directory left broken by mixed OpenCV installations fails in
    # confusing ways, so explain the cause before the original error surfaces.
    conflict_message = get_opencv_conflict_message()
    if conflict_message is not None:
        logger.error(conflict_message)
    raise

IMAGE_EXTENSIONS_LOSSY = [".jpg", ".jpeg"]
IMAGE_EXTENSIONS_LOSSLESS = [".png", ".tif", ".tiff", ".bmp"]
IMAGE_EXTENSIONS = IMAGE_EXTENSIONS_LOSSY + IMAGE_EXTENSIONS_LOSSLESS
VIDEO_EXTENSIONS = [".mp4", ".mkv", ".flv", ".avi", ".ts", ".mpg", ".mov", ".wmv"]


class Colors:
    """Color palette for visualization."""

    def __init__(self) -> None:
        """Initialize the color palette from hex color codes."""
        hex_colors = (
            "FF3838 2C99A8 FF701F 6473FF CFD231 48F90A 92CC17 3DDB86 1A9334 00D4BB "
            "FF9D97 00C2FF 344593 FFB21D 0018EC 8438FF 520085 CB38FF FF95C8 FF37C7"
        )

        self.palette = [self.hex_to_rgb(f"#{c}") for c in hex_colors.split()]
        self.n = len(self.palette)

    def __call__(self, ind: int, bgr: bool = False) -> tuple[int, int, int]:
        """Convert an index to a color code.

        Args:
            ind (int): The index to convert.
            bgr (bool, optional): Whether to return the color code in BGR format. Defaults to False.

        Returns:
            tuple: The color code in RGB or BGR format, depending on the value of `bgr`.
        """
        color_codes = self.palette[int(ind) % self.n]
        return (color_codes[2], color_codes[1], color_codes[0]) if bgr else color_codes

    @staticmethod
    def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
        """Converts a hexadecimal color code to RGB format.

        Args:
            hex_code (str): The hexadecimal color code to convert.

        Returns:
            tuple: A tuple representing the RGB values in the order (R, G, B).
        """
        rgb = []
        for i in (0, 2, 4):
            rgb.append(int(hex_code[1 + i : 1 + i + 2], 16))
        return (rgb[0], rgb[1], rgb[2])


def crop_object_predictions(
    image: np.ndarray,
    object_prediction_list: list,
    output_dir: str = "",
    file_name: str = "prediction_visual",
    export_format: str = "png",
) -> None:
    """Crops bounding boxes over the source image and exports it to the output folder.

    Args:
        image (np.ndarray): The source image to crop bounding boxes from.
        object_prediction_list: A list of object predictions.
        output_dir (str): The directory where the resulting visualizations will be exported. Defaults to an empty string.
        file_name (str): The name of the exported file. The exported file will be saved as `output_dir + file_name + ".png"`. Defaults to "prediction_visual".
        export_format (str): The format of the exported file. Can be specified as 'jpg' or 'png'. Defaults to "png".
    """  # noqa
    # create output folder if not present
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    # add bbox and mask to image if present
    for ind, object_prediction in enumerate(object_prediction_list):
        bbox = object_prediction.bbox.to_xyxy()
        category_id = object_prediction.category.id
        cropped_img = image[int(bbox[1]) : int(bbox[3]), int(bbox[0]) : int(bbox[2])]
        # a zero-area or sub-pixel box has no pixels to save
        if cropped_img.size == 0:
            continue
        save_path = os.path.join(
            output_dir,
            file_name + "_box" + str(ind) + "_class" + str(category_id) + "." + export_format,
        )
        _imwrite(save_path, cv2.cvtColor(cropped_img, cv2.COLOR_RGB2BGR))


def _is_non_ascii_windows_path(path: str) -> bool:
    """OpenCV reads Windows paths in the ANSI code page, so it can't open these."""
    return os.name == "nt" and not str(path).isascii()


def _imread(path: str, flags: int | None = None) -> np.ndarray | None:
    """cv2.imread that also reads from non-ASCII paths on Windows."""
    if not _is_non_ascii_windows_path(path):
        return cv2.imread(path) if flags is None else cv2.imread(path, flags)
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR if flags is None else flags)


# faster than the default settings of OpenCV and Pillow, and smaller files than OpenCV's
_PNG_PARAMS = [
    *(cv2.IMWRITE_PNG_COMPRESSION, 1),
    *(cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_UP),
    *(cv2.IMWRITE_PNG_STRATEGY, cv2.IMWRITE_PNG_STRATEGY_RLE),
]


def _imwrite(path: str, image: np.ndarray) -> bool:
    """cv2.imwrite with fast PNG settings that also writes to non-ASCII paths on Windows."""
    suffix = os.path.splitext(path)[1]
    params = _PNG_PARAMS if suffix.lower() == ".png" else []
    if not _is_non_ascii_windows_path(path):
        return cv2.imwrite(path, image, params)
    success, buffer = cv2.imencode(suffix, image, params)
    if not success:
        return False
    try:
        buffer.tofile(path)
    except OSError:
        return False
    return True


def convert_image_to(read_path: str, extension: str = "jpg", grayscale: bool = False) -> None:
    """Reads an image from the given path and saves it with the specified extension.

    Args:
        read_path (str): The path to the image file.
        extension (str, optional): The desired file extension for the saved image. Defaults to "jpg".
        grayscale (bool, optional): Whether to convert the image to grayscale. Defaults to False.
    """
    image = _imread(read_path)
    assert image is not None, f"Failed to read image: {read_path}"
    pre, _ = os.path.splitext(read_path)
    if grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        pre = pre + "_gray"
    save_path = pre + "." + extension
    _imwrite(save_path, image)


def read_large_image(image_path: str) -> tuple[np.ndarray, bool]:
    """Reads a large image from the specified image path.

    Args:
        image_path (str): The path to the image file.

    Returns:
        tuple: A tuple containing the image data and a flag indicating whether cv2 was used to read the image.
            The image data is a numpy array representing the image in RGB format.
            The flag is True if cv2 was used, False otherwise.
    """
    use_cv2 = True
    # read image, cv2 fails on large files
    try:
        # convert to rgb (cv2 reads in bgr)
        img_cv2 = _imread(image_path, 1)
        assert img_cv2 is not None, f"Failed to read image: {image_path}"
        img = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    except Exception as e:
        logger.error(f"OpenCV failed reading image with error {e}, trying skimage instead")
        try:
            import skimage.io
        except ImportError:
            raise ImportError(
                'Please run "pip install -U scikit-image" to install scikit-image first for large image handling.'
            )
        img = skimage.io.imread(image_path).astype(np.uint8)
        use_cv2 = False
    return img, use_cv2


def read_image(image_path: str) -> np.ndarray:
    """Loads image as a numpy array from the given path.

    Args:
        image_path (str): The path to the image file.

    Returns:
        numpy.ndarray: The loaded image as a numpy array.
    """
    return read_image_as_pil(image_path, return_arr=True)


def _to_hwc(arr: np.ndarray) -> np.ndarray:
    """Return a HWC array, transposing CHW to HWC when necessary.

    Uses channel-count heuristic (1, 3, or 4) instead of a size threshold so
    small images (height < 5 px) are handled correctly. Channel order is NOT
    changed -- callers are responsible for BGR/RGB correctness before passing in.

    Args:
        arr (numpy.ndarray): The input array to be converted to HWC format.

    Returns:
        numpy.ndarray: The input array converted to HWC format if necessary, otherwise the original array

    """
    a = np.asarray(arr)
    if a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        return np.transpose(a, (1, 2, 0))
    return a


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convert an HWC RGB array to a contiguous BGR array in one pass."""
    if image.ndim == 3 and image.shape[2] == 3 and image.dtype in (np.uint8, np.uint16, np.float32):
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(image[:, :, ::-1])


# EXIF orientation tag; values 5-8 rotate by a quarter turn and so swap width and height.
_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_QUARTER_TURNS = frozenset({5, 6, 7, 8})

# Modes Pillow converts to RGB the way OpenCV does. Deeper samples do not, and the
# dtype only says so once the whole file has been decoded, which is the cost being cut.
# CMYK is left to Pillow too, OpenCV rounds its RGB conversion differently.
_ARRAY_DECODE_MODES = frozenset({"1", "L", "LA", "P", "PA", "RGB", "RGBA"})


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB. Pillow clips 16-bit gray at 255, so its high byte is kept first, as OpenCV does."""
    if image.mode.startswith("I;16"):
        gray = Image.fromarray((np.asarray(image) >> 8).astype(np.uint8))
        gray.info = {key: value for key, value in image.info.items() if key != "transparency"}
        image = gray
    return image.convert("RGB")


def _orientation_outside_exif(image: Image.Image) -> bool:
    """Whether Pillow finds an orientation that OpenCV misses, e.g. one set only in XMP or in an AVIF file."""
    orientation = image.getexif().get(_EXIF_ORIENTATION_TAG)
    if orientation in (None, 1):
        return False
    if image.format == "AVIF":
        return True
    if image.format == "TIFF":
        # TIFF keeps its orientation in the IFD itself, not in info["exif"]
        return getattr(image, "tag_v2", {}).get(_EXIF_ORIENTATION_TAG) != orientation
    exif = Image.Exif()
    raw_exif = image.info.get("exif")
    if raw_exif:
        exif.load(raw_exif)
    return exif.get(_EXIF_ORIENTATION_TAG) != orientation


def _download_bytes(url: str) -> bytes:
    """Download the content of a URL with the standard library."""
    request = urllib.request.Request(url, headers={"User-Agent": "sahi"})
    with urllib.request.urlopen(request) as response:
        return response.read()


def _read_local_image_as_arr(path: str, exif_fix: bool = True) -> np.ndarray | None:
    """Decode a local image file straight to an HWC RGB ndarray, skipping the PIL intermediate.

    `np.asarray(PIL.Image)` goes through `Image.tobytes()`, which costs two full-size
    buffers. OpenCV plus an in-place channel swap costs one. The header decides whether
    OpenCV is asked at all, so a file it cannot match is never decoded twice.

    Args:
        path (str): Local filesystem path of the image.
        exif_fix (bool): Whether to honor the EXIF orientation tag. Defaults to True.

    Returns:
        np.ndarray | None: HWC RGB uint8 array, or None when OpenCV cannot be trusted with
            the file, so the caller can fall back to the PIL/skimage path.
    """
    # The header read has to survive the same images the decode does, and Pillow
    # refuses anything over its bomb threshold until this is cleared.
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as header:
            if header.mode not in _ARRAY_DECODE_MODES:
                return None
            if header.format == "TIFF" and "A" in header.getbands() and header.info.get("compression") != "webp":
                # OpenCV multiplies the colors by the alpha band, and GDAL marks a fourth band
                # as alpha by default, even near infrared. Pillow drops that band, but cannot
                # decode WebP inside a TIFF.
                return None
            if header.format == "TIFF" and header.getexif().get(_EXIF_ORIENTATION_TAG) in _EXIF_QUARTER_TURNS:
                # Pillow's TIFF plugin turns a quarter-turned image whatever exif_fix
                # says, so OpenCV is not guaranteed to land on the same pixels.
                return None
            if exif_fix and _orientation_outside_exif(header):
                # Pillow also reads the orientation from XMP, OpenCV only from EXIF
                return None
    except Exception:
        # Whatever the PIL path would have to handle itself, including what only
        # skimage reads, is not this function's to decode.
        return None

    flags = cv2.IMREAD_COLOR
    if not exif_fix:
        flags |= cv2.IMREAD_IGNORE_ORIENTATION
    try:
        bgr = _imread(path, flags)
    except cv2.error:
        # over its pixel cap OpenCV raises rather than returning None; PIL reads these
        return None
    if bgr is None:
        return None
    # in-place, so no second full-size buffer
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=bgr)


def read_image_size(image: Image.Image | str | os.PathLike | np.ndarray, exif_fix: bool = True) -> tuple[int, int]:
    """Return the (width, height) `read_image_as_pil` would produce, without decoding it.

    For a local path only the header is read. Decoding a gigapixel scan just to ask for
    its dimensions costs gigabytes.

    Args:
        image: The image to size. An image path or URL (str), a numpy image (np.ndarray), or a PIL.Image object.
        exif_fix: Whether the caller will apply the EXIF orientation, as `read_image_as_pil`
            does by default. Ignored for TIFF, which Pillow's plugin rotates either way.

    Returns:
        The image size as (width, height).

    Example:
        >>> from sahi.utils.cv import read_image_size
        >>> read_image_size("tests/data/small-vehicles1.jpeg")
        (1068, 580)
    """
    if isinstance(image, np.ndarray):
        # read_image_as_pil transposes CHW input, so the reported size must match that
        hwc = _to_hwc(image)
        return hwc.shape[1], hwc.shape[0]
    if isinstance(image, Image.Image):
        return image.size
    if str(image).startswith("http"):
        # remote images have no local header to peek at, so there is nothing to save
        return read_image_as_pil(image, exif_fix=exif_fix).size

    # https://stackoverflow.com/questions/56174099/how-to-load-images-larger-than-max-image-pixels-with-pil
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(image) as image_pil:
            width, height = image_pil.size
            if image_pil.getexif().get(_EXIF_ORIENTATION_TAG) in _EXIF_QUARTER_TURNS:
                stored = (
                    (image_pil.tag_v2.get(256), image_pil.tag_v2.get(257))
                    if isinstance(image_pil, TiffImagePlugin.TiffImageFile)
                    else (None, None)
                )
                if None not in stored:
                    # a TIFF turns inside the plugin whatever exif_fix says, and tags 256/257 keep the stored size
                    swap = stored == (width, height)
                else:
                    swap = exif_fix
                if swap:
                    return height, width
    except FileNotFoundError:
        raise
    except Exception as error:
        # read_image_as_pil falls back to skimage, so sizing must not be stricter than decoding
        logger.debug(f"header read of {image} failed ({error}), sizing from a full decode instead")
        return read_image_as_pil(image, exif_fix=exif_fix).size
    return width, height


@overload
def read_image_as_pil(
    image: Image.Image | str | os.PathLike | np.ndarray,
    exif_fix: bool = True,
    return_arr: Literal[False] = False,
) -> Image.Image: ...


@overload
def read_image_as_pil(
    image: Image.Image | str | os.PathLike | np.ndarray,
    exif_fix: bool = True,
    *,
    return_arr: Literal[True],
) -> np.ndarray: ...


@overload
def read_image_as_pil(
    image: Image.Image | str | os.PathLike | np.ndarray,
    exif_fix: bool = True,
    return_arr: bool = False,
) -> Image.Image | np.ndarray: ...


def read_image_as_pil(
    image: Image.Image | str | os.PathLike | np.ndarray,
    exif_fix: bool = True,
    return_arr: bool = False,
) -> Image.Image | np.ndarray:
    """Loads an image as PIL.Image.Image (or np.ndarray when return_arr=True).

    Args:
        image (Union[Image.Image, str, os.PathLike, np.ndarray]): The image to be loaded. It can be an image path
            (str or path-like) or URL (str), a numpy image (np.ndarray), or a PIL.Image object.
        exif_fix (bool): Whether to apply the EXIF orientation to the image. Defaults to True.
        return_arr (bool): When True, return an HWC RGB ndarray. Local paths decode straight
            to one; other inputs convert from PIL before returning. Defaults to False.

    Returns:
        PIL.Image.Image | np.ndarray: The loaded image.
    """
    # https://stackoverflow.com/questions/56174099/how-to-load-images-larger-than-max-image-pixels-with-pil
    Image.MAX_IMAGE_PIXELS = None

    if isinstance(image, os.PathLike):
        # read_image_size takes a Path, so rejecting one here meant a path could size but not decode
        image = os.fspath(image)

    if isinstance(image, Image.Image):
        if image.mode != "RGB":
            # an image path is converted to RGB below, an opened image has to match it
            image = _to_rgb(image)
        if return_arr:
            return np.asarray(image)
        return image
    elif isinstance(image, str):
        # local files decode straight to an array; URLs still need the download path below
        if return_arr and not str(image).startswith("http"):
            image_arr = _read_local_image_as_arr(image, exif_fix=exif_fix)
            if image_arr is not None:
                return image_arr
        # read image if str image path is provided
        try:
            source = BytesIO(_download_bytes(image)) if image.startswith("http") else image
            image_pil = _to_rgb(Image.open(source))
            if exif_fix:
                ImageOps.exif_transpose(image_pil, in_place=True)
        except Exception as e:  # handle large/tiff image reading
            logger.error(f"PIL failed reading image with error {e}, trying skimage instead")
            try:
                import skimage.io
            except ImportError:
                raise ImportError("Please run 'pip install -U scikit-image imagecodecs' for large image handling.")
            image_sk = skimage.io.imread(image).astype(np.uint8)
            # grayscale and RGBA arrays become RGB there, as Pillow does above
            return read_image_as_pil(image_sk, return_arr=return_arr)
        if return_arr:
            return np.asarray(image_pil)
        return image_pil
    elif isinstance(image, np.ndarray):
        arr = _to_hwc(image)
        # grayscale and RGBA arrays become RGB, as images in those modes do
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, np.newaxis], 3, axis=2)
        elif arr.shape[2] in (1, 2):  # gray, or gray with alpha
            arr = np.repeat(arr[:, :, :1], 3, axis=2)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if return_arr:
            return arr
        return Image.fromarray(arr)
    else:
        raise TypeError("read image with 'pillow' using 'Image.open()'")


def select_random_color() -> list[int]:
    """Selects a random color from a predefined list of colors.

    Returns:
        list: A list representing the RGB values of the selected color.
    """
    colors = [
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
    return colors[random.randrange(0, 10)]


def apply_color_mask(image: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """Applies color mask to given input image.

    Args:
        image (np.ndarray): The input image to apply the color mask to.
        color (tuple): The RGB color tuple to use for the mask.

    Returns:
        np.ndarray: The resulting image with the applied color mask.
    """
    colored_mask = np.zeros((*image.shape, 3), dtype=np.uint8)
    colored_mask[image == 1] = color
    return colored_mask


def get_video_reader(
    source: str,
    save_dir: str,
    frame_skip_interval: int,
    export_visual: bool = False,
    view_visual: bool = False,
) -> tuple[Generator[Image.Image], cv2.VideoWriter | None, str, int]:
    """Creates OpenCV video capture object from given video file path.

    Args:
        source: Video file path
        save_dir: Video export directory
        frame_skip_interval: Frame skip interval
        export_visual: Set True if you want to export visuals
        view_visual: Set True if you want to render visual

    Returns:
        iterator: Pillow Image
        video_writer: cv2.VideoWriter
        video_file_name: video name with extension
    """
    # get video name with extension
    video_file_name = os.path.basename(source)
    # get video from video path
    video_capture = cv2.VideoCapture(source)

    # one frame is yielded per frame_skip_interval + 1 source frames
    num_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT)) // (frame_skip_interval + 1)

    def skip_frames(video_capture: cv2.VideoCapture, frame_skip_interval: int) -> None:
        # Step over the skipped frames instead of seeking past them. A seek goes back to an
        # earlier keyframe and decodes forward from there, so seeking before every read decodes
        # many frames for each one returned, even when no frame is skipped.
        for _ in range(frame_skip_interval):
            if not video_capture.grab():
                break

    def read_video_frame(video_capture: cv2.VideoCapture, frame_skip_interval: int) -> Generator[Image.Image]:
        if view_visual:
            window_name = f"Prediction of {video_file_name!s}"
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
            default_image = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.imshow(window_name, default_image)

            while video_capture.isOpened():
                skip_frames(video_capture, frame_skip_interval)

                k = cv2.waitKey(20)
                frame_num = video_capture.get(cv2.CAP_PROP_POS_FRAMES)

                if k == 27:
                    print(
                        "\n===========================Closing==========================="
                    )  # Exit the prediction, Key = Esc
                    exit()
                if k == 100:
                    frame_num += 100  # Skip 100 frames, Key = d
                if k == 97:
                    frame_num -= 100  # Prev 100 frames, Key = a
                if k == 103:
                    frame_num += 20  # Skip 20 frames, Key = g
                if k == 102:
                    frame_num -= 20  # Prev 20 frames, Key = f
                if k in (100, 97, 103, 102):
                    video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_num)

                ret, frame = video_capture.read()
                if not ret:
                    print("\n=========================== Video Ended ===========================")
                    break
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        else:
            while video_capture.isOpened():
                skip_frames(video_capture, frame_skip_interval)

                ret, frame = video_capture.read()
                if not ret:
                    print("\n=========================== Video Ended ===========================")
                    break
                yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if export_visual:
        # get video properties and create VideoWriter object, keeping the source duration
        fps = video_capture.get(cv2.CAP_PROP_FPS) / (frame_skip_interval + 1)

        w = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        size = (w, h)
        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(os.path.join(save_dir, video_file_name), fourcc, fps, size)
    else:
        video_writer = None

    return read_video_frame(video_capture, frame_skip_interval), video_writer, video_file_name, num_frames


def visualize_prediction(
    image: np.ndarray,
    boxes: list[list],
    classes: list[str],
    masks: list[np.ndarray] | None = None,
    rect_th: int | None = None,
    text_size: float | None = None,
    text_th: int | None = None,
    color: tuple | None = None,
    hide_labels: bool = False,
    output_dir: str | None = None,
    file_name: str | None = "prediction_visual",
) -> dict:
    """Visualizes prediction classes, bounding boxes over the source image and exports it to output folder.

    Args:
        image (np.ndarray): The source image.
        boxes (List[List]): List of bounding boxes coordinates.
        classes (List[str]): List of class labels corresponding to each bounding box.
        masks (Optional[List[np.ndarray]], optional): List of masks corresponding to each bounding box. Defaults to None.
        rect_th (int, optional): Thickness of the bounding box rectangle. Defaults to None.
        text_size (float, optional): Size of the text for class labels. Defaults to None.
        text_th (int, optional): Thickness of the text for class labels. Defaults to None.
        color (tuple, optional): Color of the bounding box and text. Defaults to None.
        hide_labels (bool, optional): Whether to hide the class labels. Defaults to False.
        output_dir (Optional[str], optional): Output directory to save the visualization. Defaults to None.
        file_name (Optional[str], optional): File name for the saved visualization. Defaults to "prediction_visual".

    Returns:
        dict: A dictionary containing the visualized image and the elapsed time for the visualization process.
    """  # noqa
    elapsed_time = time.time()
    # deepcopy image so that original is not altered
    image = copy.deepcopy(image)
    # select predefined classwise color palette if not specified
    if color is None:
        colors = Colors()
    else:
        colors = None
    # set rect_th for boxes
    rect_th = rect_th or max(round(sum(image.shape) / 2 * 0.003), 2)
    # set text_th for category names
    text_th = text_th or max(rect_th - 1, 1)
    # set text_size for category names
    text_size = text_size or rect_th / 3

    # add masks to image if present
    if masks is not None and color is None:
        logger.error("Cannot add mask, no color tuple given")
    elif masks is not None and color is not None:
        for mask in masks:
            # deepcopy mask so that original is not altered
            mask = copy.deepcopy(mask)
            # draw mask
            rgb_mask = apply_color_mask(np.squeeze(mask), color)
            image = cv2.addWeighted(image, 1, rgb_mask, 0.6, 0)

    # add bboxes to image if present
    for box_indice in range(len(boxes)):
        # deepcopy boxso that original is not altered
        box = copy.deepcopy(boxes[box_indice])
        class_ = classes[box_indice]

        # set color
        if colors is not None:
            mycolor = colors(int(class_))
        elif color is not None:
            mycolor = color
        else:
            logger.error("color cannot be defined")
            continue

        # set bbox points
        point1, point2 = [int(box[0]), int(box[1])], [int(box[2]), int(box[3])]
        # visualize boxes
        cv2.rectangle(
            image,
            point1,
            point2,
            color=mycolor,
            thickness=rect_th,
        )

        if not hide_labels:
            # arange bounding box text location
            label = f"{class_}"
            box_width, box_height = cv2.getTextSize(label, 0, fontScale=text_size, thickness=text_th)[
                0
            ]  # label width, height
            outside = point1[1] - box_height - 3 >= 0  # label fits outside box
            point2 = [point1[0] + box_width, point1[1] - box_height - 3 if outside else point1[1] + box_height + 3]
            # add bounding box text
            cv2.rectangle(image, point1, point2, color or (0, 0, 0), -1, cv2.LINE_AA)  # filled
            cv2.putText(
                image,
                label,
                (point1[0], point1[1] - 2 if outside else point1[1] + box_height + 2),
                0,
                text_size,
                (255, 255, 255),
                thickness=text_th,
            )
    if output_dir:
        # create output folder if not present
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        # save inference result
        save_path = os.path.join(output_dir, (file_name or "unknown") + ".png")
        _imwrite(save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    elapsed_time = time.time() - elapsed_time
    return {"image": image, "elapsed_time": elapsed_time}


def visualize_object_predictions(
    image: np.ndarray,
    object_prediction_list: list,
    rect_th: int | None = None,
    text_size: float | None = None,
    text_th: int | None = None,
    color: tuple | None = None,
    hide_labels: bool = False,
    hide_conf: bool = False,
    output_dir: str | None = None,
    file_name: str | None = "prediction_visual",
    export_format: str | None = "png",
) -> dict:
    """Visualize object predictions with bounding boxes and category names.

    Args:
        image: Input image as numpy array.
        object_prediction_list: List of prediction.ObjectPrediction instances.
        rect_th: rectangle thickness
        text_size: size of the category name over box
        text_th: text thickness
        color: annotation color in the form: (0, 255, 0)
        hide_labels: hide labels
        hide_conf: hide confidence
        output_dir: directory for resulting visualization to be exported
        file_name: exported file will be saved as: output_dir+file_name+".png"
        export_format: can be specified as 'jpg' or 'png'
    """
    elapsed_time = time.time()
    # deepcopy image so that original is not altered
    image = copy.deepcopy(image)
    # select predefined classwise color palette if not specified
    if color is None:
        colors = Colors()
    else:
        colors = None
    # set rect_th for boxes
    rect_th = rect_th or max(round(sum(image.shape) / 2 * 0.003), 2)
    # set text_th for category names
    text_th = text_th or max(rect_th - 1, 1)
    # set text_size for category names
    text_size = text_size or rect_th / 3

    # add masks or obb polygons to image if present
    for object_prediction in object_prediction_list:
        # arange label to be displayed
        label = f"{object_prediction.category.name}"
        if not hide_conf:
            label += f" {object_prediction.score.value:.2f}"
        # set color
        if colors is not None:
            color = colors(object_prediction.category.id)
        # visualize masks or obb polygons if present
        has_mask = object_prediction.mask is not None
        is_obb_pred = False
        if has_mask:
            segmentation = object_prediction.mask.segmentation
            if len(segmentation) == 1 and len(segmentation[0]) == 8:
                # an upright rectangle is the outline of a mask that fills its box, not a rotated box
                is_obb_pred = any(len(set(coords)) != 2 for coords in (segmentation[0][::2], segmentation[0][1::2]))

            if is_obb_pred:
                points = np.array(segmentation).reshape((-1, 1, 2)).astype(np.int32)
                cv2.polylines(image, [points], isClosed=True, color=color or (0, 0, 0), thickness=rect_th)

                if not hide_labels:
                    lowest_point = points[int(np.argmax(points[:, :, 1]))][0]
                    box_width, box_height = cv2.getTextSize(label, 0, fontScale=text_size, thickness=text_th)[0]
                    outside = lowest_point[1] - box_height - 3 >= 0
                    text_bg_point1 = (
                        lowest_point[0],
                        lowest_point[1] - box_height - 3 if outside else lowest_point[1] + 3,
                    )
                    text_bg_point2 = (lowest_point[0] + box_width, lowest_point[1])
                    cv2.rectangle(
                        image, text_bg_point1, text_bg_point2, color or (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA
                    )
                    cv2.putText(
                        image,
                        label,
                        (lowest_point[0], lowest_point[1] - 2 if outside else lowest_point[1] + box_height + 2),
                        0,
                        text_size,
                        (255, 255, 255),
                        thickness=text_th,
                    )
            else:
                # draw mask, filling and blending only the part of the image it covers
                minx, miny, maxx, maxy = object_prediction.bbox.to_xyxy()
                left, top = int(minx), int(miny)
                region = image[top : int(np.ceil(maxy)), left : int(np.ceil(maxx))]
                if region.size:
                    outline = [
                        (np.reshape(polygon, (-1, 2)) - (left, top)).ravel().tolist() for polygon in segmentation
                    ]
                    bool_mask = get_bool_mask_from_coco_segmentation(outline, region.shape[1], region.shape[0])
                    region[:] = cv2.addWeighted(region, 1, apply_color_mask(bool_mask, color or (0, 0, 0)), 0.6, 0)

        # add bboxes to image if is_obb_pred=False
        if not is_obb_pred:
            bbox = object_prediction.bbox.to_xyxy()

            # set bbox points
            point1, point2 = (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3]))
            # visualize boxes
            cv2.rectangle(
                image,
                point1,
                point2,
                color=color or (0, 0, 0),
                thickness=rect_th,
            )

            if not hide_labels:
                box_width, box_height = cv2.getTextSize(label, 0, fontScale=text_size, thickness=text_th)[
                    0
                ]  # label width, height
                outside = point1[1] - box_height - 3 >= 0  # label fits outside box
                point2 = (point1[0] + box_width, point1[1] - box_height - 3 if outside else point1[1] + box_height + 3)
                # add bounding box text
                cv2.rectangle(image, point1, point2, color or (0, 0, 0), -1, cv2.LINE_AA)  # filled
                cv2.putText(
                    image,
                    label,
                    (point1[0], point1[1] - 2 if outside else point1[1] + box_height + 2),
                    0,
                    text_size,
                    (255, 255, 255),
                    thickness=text_th,
                )

    # export if output_dir is present
    if output_dir is not None:
        # export image with predictions
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        # save inference result
        save_path = str(Path(output_dir) / ((file_name or "") + "." + (export_format or "")))
        _imwrite(save_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    elapsed_time = time.time() - elapsed_time
    return {"image": image, "elapsed_time": elapsed_time}


def get_coco_segmentation_from_bool_mask(bool_mask: np.ndarray, origin: tuple[int, int] = (0, 0)) -> list[list[float]]:
    """Convert boolean mask to COCO segmentation format.

    Converts a 2D boolean mask to COCO polygon format:
    [
        [x1, y1, x2, y2, x3, y3, ...],
        [x1, y1, x2, y2, x3, y3, ...],
        ...
    ].

    The polygons follow the outer edges of the mask pixels, the way COCO reads them, so a mask
    covering columns 0 to 9 gives a polygon from x=0 to x=10 with the same area and bbox as the mask.

    Args:
        bool_mask: Mask to convert.
        origin: (x, y) of the top left mask pixel, for a mask cut out of a larger one.
    """
    # Generate polygons from mask
    # drop batch or channel axes only, so a mask that is one row or one column tall stays 2D
    mask = bool_mask
    while mask.ndim > 2 and 1 in mask.shape:
        mask = mask.squeeze(axis=mask.shape.index(1))
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return []
    # OpenCV traces the centers of the border pixels. At twice the size every pixel is split in
    # two, so each traced point lies on one side of a pixel edge and maps back onto that edge.
    mask = mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1].astype(np.uint8)
    mask = cv2.resize(mask, (mask.shape[1] * 2, mask.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    mask = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    offset = (2 * int(cols[0]) - 1, 2 * int(rows[0]) - 1)
    contour_result = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=offset)
    polygons = contour_result[0] if len(contour_result) == 2 else contour_result[1]
    # Convert polygon to coco segmentation
    coco_segmentation = []
    for polygon in polygons:
        points = (polygon.reshape(-1, 2) + 1) // 2 + origin
        # corners and diagonal steps map onto the same edge point twice, keep it once
        is_new = points != points[np.arange(-1, len(points) - 1)]
        points = points[is_new[:, 0] | is_new[:, 1]]
        segmentation = points.flatten().tolist()
        # at least 3 points needed for a polygon
        if len(segmentation) >= 6:
            coco_segmentation.append(segmentation)
    return coco_segmentation


def get_bool_mask_from_coco_segmentation(coco_segmentation: list[list[float]], width: int, height: int) -> np.ndarray:
    """Convert COCO segmentation to a 2D boolean mask.

    A pixel is set when its center lies inside the polygons (even-odd rule, so holes stay empty),
    the same way pycocotools fills polygons.

    Args:
        coco_segmentation: List of polygons representing the COCO segmentation.
        width: Width of the boolean mask.
        height: Height of the boolean mask.

    Returns:
        2D boolean mask of size (height, width).
    """
    mask = np.zeros((height, width), dtype=bool)
    polygons = [np.asarray(polygon, dtype=float).reshape(-1, 2) for polygon in coco_segmentation if len(polygon) >= 6]
    if not polygons or height <= 0 or width <= 0:
        return mask
    starts = np.concatenate(polygons)
    ends = np.concatenate([part for polygon in polygons for part in (polygon[1:], polygon[:1])])
    # only the pixels whose centers lie within the bounds of the polygons can be inside
    first_row = max(int(np.ceil(starts[:, 1].min() - 0.5)), 0)
    last_row = min(int(np.floor(starts[:, 1].max() - 0.5)), height - 1)
    first_col = max(int(np.ceil(starts[:, 0].min() - 0.5)), 0)
    last_col = min(int(np.floor(starts[:, 0].max() - 0.5)), width - 1)
    if first_row > last_row or first_col > last_col:
        return mask
    row_centers = np.arange(first_row, last_row + 1) + 0.5
    # Each edge crosses a half-open range of row centers [lower y, upper y).
    # Expand just those ranges instead of comparing every edge to every row.
    start_rows = np.searchsorted(row_centers, starts[:, 1])
    end_rows = np.searchsorted(row_centers, ends[:, 1])
    counts = np.abs(end_rows - start_rows)
    edge_ind = np.repeat(np.arange(len(starts)), counts)
    # Offset each run of consecutive indices so it ends at the edge's upper row (exclusive).
    offsets = np.maximum(start_rows, end_rows) - np.cumsum(counts)
    row_ind = np.arange(len(edge_ind)) + offsets[edge_ind]
    start, end = starts[edge_ind], ends[edge_ind]
    xs = start[:, 0] + (row_centers[row_ind] - start[:, 1]) / (end[:, 1] - start[:, 1]) * (end[:, 0] - start[:, 0])
    # a pixel is inside when an odd number of crossings lie left of its center
    first_inside_col = np.clip(np.ceil(xs - 0.5), first_col, last_col + 1).astype(int) - first_col
    # Only the parity matters. Toggle in the output itself, once per crossing even at repeated indices.
    region = mask[first_row : last_row + 1, first_col : last_col + 1]
    visible = first_inside_col < region.shape[1]
    np.bitwise_xor.at(region, (row_ind[visible], first_inside_col[visible]), True)
    np.bitwise_xor.accumulate(region, axis=1, out=region)
    return mask


def get_bool_mask_from_rle(rle: dict) -> np.ndarray:
    """Decode a COCO RLE segmentation to a 2D boolean mask.

    Args:
        rle: Dict with "size" as [height, width] and "counts" as a list or as the compressed string of pycocotools.

    Returns:
        2D boolean mask of size (height, width).
    """
    height, width = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, (str, bytes)):
        counts = _decompress_rle_counts(counts)
    # the runs go down the columns and start with the background
    values = np.arange(len(counts)) % 2 == 1
    return np.repeat(values, counts).reshape(width, height).T


def _decompress_rle_counts(compressed: str | bytes) -> list[int]:
    """Return the run lengths of a compressed COCO RLE string."""
    if isinstance(compressed, str):
        compressed = compressed.encode()
    counts: list[int] = []
    value = shift = 0
    for char in compressed:
        # a character holds 5 bits, lowest bits first, and a flag that tells if the number goes on
        bits = char - 48
        value |= (bits & 0x1F) << shift
        shift += 5
        if bits & 0x20:
            continue
        if bits & 0x10:  # the sign bit
            value -= 1 << shift
        # from the fourth run on, the difference to the run two places back is stored
        counts.append(value + counts[-2] if len(counts) > 2 else value)
        value = shift = 0
    return counts


def get_bbox_from_bool_mask(bool_mask: np.ndarray) -> list[int] | None:
    """Generate VOC bounding box [xmin, ymin, xmax, ymax] from given boolean mask.

    Args:
        bool_mask (np.ndarray): 2D boolean mask.

    Returns:
        Optional[List[int]]: VOC bounding box [xmin, ymin, xmax, ymax] or None if no bounding box is found.
    """
    rows = np.any(bool_mask, axis=1)
    cols = np.any(bool_mask, axis=0)

    if not np.any(rows) or not np.any(cols):
        return None

    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]

    return [xmin, ymin, xmax, ymax]


def get_bbox_from_coco_segmentation(coco_segmentation: list) -> list | None:
    """Generate voc box ([xmin, ymin, xmax, ymax]) from given coco segmentation."""
    xs = []
    ys = []
    for segm in coco_segmentation:
        xs.extend(segm[::2])
        ys.extend(segm[1::2])
    if len(xs) == 0 or len(ys) == 0:
        return None
    xmin = min(xs)
    xmax = max(xs)
    ymin = min(ys)
    ymax = max(ys)
    return [xmin, ymin, xmax, ymax]


def yolo_bbox_to_voc_bbox(yolo_bbox: list[float], image_width: int, image_height: int) -> list[float]:
    """Convert YOLO format bounding box to VOC format.

    Converts normalized YOLO format [x_center, y_center, width, height] to absolute
    VOC format [xmin, ymin, xmax, ymax] pixel coordinates.

    Args:
        yolo_bbox: list of [x_center, y_center, width, height]
        image_width: width of the image
        image_height: height of the image

    Returns:
        list of [xmin, ymin, xmax, ymax]
    """
    x_c, y_c, w, h = yolo_bbox
    xmin = (x_c - w / 2) * image_width
    ymin = (y_c - h / 2) * image_height
    xmax = (x_c + w / 2) * image_width
    ymax = (y_c + h / 2) * image_height
    return [xmin, ymin, xmax, ymax]


def get_coco_segmentation_from_obb_points(obb_points: np.ndarray) -> list[list[float]]:
    """Convert OBB (Oriented Bounding Box) points to COCO polygon format.

    Args:
        obb_points: np.ndarray
            OBB points tensor from ultralytics.engine.results.OBB
            Shape: (4, 2) containing 4 points with (x,y) coordinates each

    Returns:
        List[List[float]]: Polygon points in COCO format
            [[x1, y1, x2, y2, x3, y3, x4, y4], [...], ...]
    """
    # Flatten (4, 2) to [x1, y1, ..., x4, y4] and close it by repeating the first point
    points = obb_points.reshape(-1).tolist()
    return [[*points, *points[:2]]] if points else []


def normalize_numpy_image(image: np.ndarray) -> np.ndarray:
    """Normalizes numpy image."""
    max_value = np.max(image)
    return image / (max_value if max_value != 0 else 1)


def ipython_display(image: np.ndarray) -> None:
    """Displays numpy image in notebook.

    If input image is in range 0..1, please first multiply img by 255
    Assumes image is ndarray of shape [height, width, channels] where channels can be 1, 3 or 4
    """
    import IPython.display

    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    _, ret = cv2.imencode(".png", image)
    i = IPython.display.Image(data=ret)
    IPython.display.display(i)
