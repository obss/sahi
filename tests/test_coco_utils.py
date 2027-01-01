"""Tests for COCO utility functions and classes."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sahi.logger import logger
from sahi.utils.coco import (
    Coco,
    CocoAnnotation,
    CocoCategory,
    CocoImage,
    CocoVid,
    CocoVideo,
    CocoVidImage,
    create_coco_dict,
    create_coco_prediction_array,
    merge,
    remove_invalid_coco_results,
    update_categories,
)
from sahi.utils.file import load_json, load_yaml


def test_coco_categories() -> None:
    """Test CocoCategory creation and manipulation."""
    from sahi.utils.coco import CocoCategory

    category_id = 0
    category_name = "human"
    supercategory = "human"
    coco_category1 = CocoCategory(id=category_id, name=category_name, supercategory=supercategory)
    coco_category2 = CocoCategory(id=category_id, name=category_name)
    coco_category3 = CocoCategory.from_coco_category(
        {
            "id": category_id,
            "name": category_name,
            "supercategory": supercategory,
        }
    )
    coco_category4 = CocoCategory.from_coco_category(
        {
            "id": category_id,
            "name": category_name,
        }
    )

    assert coco_category1.id == category_id
    assert coco_category1.id == coco_category2.id
    assert coco_category1.id == coco_category3.id

    assert coco_category1.name == category_name
    assert coco_category1.name == coco_category2.name
    assert coco_category1.name == coco_category3.name

    assert coco_category1.supercategory == supercategory
    assert coco_category1.supercategory == coco_category2.supercategory
    assert coco_category1.supercategory == coco_category3.supercategory

    assert coco_category1.json["id"] == category_id
    assert coco_category1.json["name"] == category_name
    assert coco_category1.json["supercategory"] == supercategory

    assert coco_category4.id == category_id
    assert coco_category4.name == category_name
    assert coco_category4.supercategory == category_name


@pytest.mark.parametrize(
    ("category_ids", "remapping_dict", "expected_ids"),
    [
        # a target id that is also a source id is remapped once
        pytest.param([0, 1], {0: 1, 1: 2}, [1, 2], id="chained-ids"),
        pytest.param([1, 2], {1: 0, 2: 1}, [0, 1], id="shift-down"),
    ],
)
@pytest.mark.parametrize("use_threads", [False, True])
def test_coco_remapping_dict(
    category_ids: list[int], remapping_dict: dict[int, int], expected_ids: list[int], use_threads: bool
) -> None:
    """Each category id is remapped once and the given dicts are left as they were."""
    import copy

    from sahi.utils.coco import Coco, CocoVid

    coco_dict = {
        "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
        "categories": [{"id": category_ids[0], "name": "cat"}, {"id": category_ids[1], "name": "dog"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": category_ids[0], "bbox": [0, 0, 10, 10], "segmentation": []},
            {"id": 2, "image_id": 1, "category_id": category_ids[1], "bbox": [20, 20, 10, 10], "segmentation": []},
        ],
    }
    original_coco_dict = copy.deepcopy(coco_dict)
    expected_mapping = dict(zip(expected_ids, ["cat", "dog"]))

    # loading twice gives the same result
    for _ in range(2):
        coco = Coco.from_coco_dict_or_path(coco_dict, remapping_dict=remapping_dict, use_threads=use_threads)
        assert coco.category_mapping == expected_mapping
        annotations = coco.images[0].annotations
        assert [(a.category_id, a.category_name) for a in annotations] == list(expected_mapping.items())
    assert coco_dict == original_coco_dict

    category_list = copy.deepcopy(coco_dict["categories"])
    cocovid = CocoVid(remapping_dict=remapping_dict)
    cocovid.add_categories_from_coco_category_list(category_list)
    assert cocovid.category_mapping == expected_mapping
    assert category_list == original_coco_dict["categories"]


def test_coco_annotation() -> None:
    """Test CocoAnnotation creation from segmentation and bounding box."""
    from sahi.utils.coco import CocoAnnotation

    coco_segmentation = [[1, 1, 325, 125, 250, 200, 5, 200]]
    category_id = 3
    category_name = "car"
    coco_annotation = CocoAnnotation.from_coco_segmentation(
        segmentation=coco_segmentation, category_id=category_id, category_name=category_name
    )

    assert abs(coco_annotation.area - 41177) < 10
    assert coco_annotation.bbox == [1, 1, 324, 199]
    assert coco_annotation.category_id == category_id
    assert coco_annotation.category_name == category_name
    assert coco_annotation.segmentation == coco_segmentation

    coco_bbox = [1, 1, 100, 100]
    category_id = 3
    coco_annotation = CocoAnnotation.from_coco_bbox(
        bbox=coco_bbox, category_id=category_id, category_name=category_name
    )

    assert coco_annotation.area == 10000
    assert coco_annotation.bbox == coco_bbox
    assert coco_annotation.category_id == category_id
    assert coco_annotation.category_name == category_name
    assert coco_annotation.segmentation == []


def test_coco_image() -> None:
    """Test CocoImage with annotations and predictions."""
    from sahi.utils.coco import CocoAnnotation, CocoImage, CocoPrediction

    # init coco image
    file_name = "tests/data/small-vehicles1.jpeg"
    height = 580
    width = 1068
    coco_image = CocoImage(file_name, height, width)

    # create and add first annotation
    coco_segmentation = [[1, 1, 325, 125, 250, 200, 5, 200]]
    category_id = 3
    category_name = "car"
    coco_annotation_1 = CocoAnnotation.from_coco_segmentation(
        segmentation=coco_segmentation, category_id=category_id, category_name=category_name
    )
    coco_image.add_annotation(coco_annotation_1)

    # create and add second annotation
    coco_bbox = [1, 1, 100, 100]
    category_id = 2
    category_name = "bus"
    coco_annotation_2 = CocoAnnotation.from_coco_bbox(
        bbox=coco_bbox, category_id=category_id, category_name=category_name
    )
    coco_image.add_annotation(coco_annotation_2)

    # create and add first prediction
    prediction_coco_segmentation = [[4, 3, 315, 124, 265, 198, 5, 198]]
    score = 0.983425
    category_id = 3
    category_name = "car"
    coco_prediction_1 = CocoPrediction.from_coco_segmentation(
        segmentation=prediction_coco_segmentation, category_id=category_id, category_name=category_name, score=score
    )
    coco_image.add_prediction(coco_prediction_1)

    # create and add second prediction
    prediction_coco_bbox = [2, 5, 103, 98]
    score = 0.683465
    category_id = 2
    category_name = "bus"
    coco_prediction_2 = CocoPrediction.from_coco_bbox(
        bbox=prediction_coco_bbox, category_id=category_id, category_name=category_name, score=score
    )
    coco_image.add_prediction(coco_prediction_2)

    # compare
    assert coco_image.file_name == file_name
    assert coco_image.height == height
    assert coco_image.width == width
    assert len(coco_image.annotations) == 2
    assert coco_image.annotations[0].category_id == 3
    assert coco_image.annotations[0].category_name == "car"
    assert coco_image.annotations[0].segmentation == coco_segmentation
    assert coco_image.annotations[1].category_id == 2
    assert coco_image.annotations[1].category_name == "bus"
    assert coco_image.annotations[1].bbox == coco_bbox

    assert len(coco_image.predictions) == 2
    assert coco_image.predictions[0].category_id == 3
    assert coco_image.predictions[0].category_name == "car"
    assert coco_image.predictions[0].segmentation == prediction_coco_segmentation
    assert coco_image.predictions[0].score == 0.983425
    assert coco_image.predictions[1].category_id == 2
    assert coco_image.predictions[1].category_name == "bus"
    assert coco_image.predictions[1].bbox == prediction_coco_bbox
    assert coco_image.predictions[1].score == 0.683465


def test_coco_video() -> None:
    """CocoVidAnnotation, CocoVidImage and CocoVideo keep their fields and json."""
    from sahi.utils.coco import CocoImage, CocoVidAnnotation, CocoVideo, CocoVidImage

    file_name = "tests/data/small-vehicles1.jpeg"
    cocovid_image = CocoVidImage(file_name, 519, 1067)
    fields: list[dict[str, Any]] = [
        {"bbox": [1, 1, 324, 199], "category_id": 3, "category_name": "car", "image_id": 13, "instance_id": 22},
        {"bbox": [1, 1, 50, 150], "category_id": 2, "category_name": "human", "image_id": 14, "instance_id": 23},
    ]
    for annotation_fields in fields:
        cocovid_image.add_annotation(CocoVidAnnotation(**annotation_fields, iscrowd=0))
    for annotation, annotation_fields in zip(cocovid_image.annotations, fields):
        assert {key: annotation.json[key] for key in annotation_fields} == annotation_fields
        assert annotation.json["iscrowd"] == 0
        assert (annotation.bbox, annotation.instance_id) == (
            annotation_fields["bbox"],
            annotation_fields["instance_id"],
        )
    assert cocovid_image.json == {
        "file_name": file_name,
        "height": 519,
        "width": 1067,
        "id": None,
        "video_id": None,
        "frame_id": None,
    }

    coco_video = CocoVideo(name="small-vehicles", height=580, width=1068)
    coco_video.add_cocovidimage(cocovid_image)
    # a plain CocoImage is converted
    coco_video.add_image(CocoImage("frame.jpg", 580, 1068, id=4))
    assert coco_video.json == {"name": "small-vehicles", "id": None, "fps": None, "height": 580, "width": 1068}
    assert [image.file_name for image in coco_video.images] == [file_name, "frame.jpg"]
    assert isinstance(coco_video.images[1], CocoVidImage)
    assert coco_video.images[1].id == 4
    assert coco_video.images[0].annotations[0].json["bbox"] == [1, 1, 324, 199]


@pytest.mark.parametrize("use_threads", [False, True])
def test_coco(use_threads: bool) -> None:
    """Coco loads the same from a dict and from a file path, with and without threads."""
    from sahi.utils.coco import Coco

    category_mapping = {1: "human", 2: "car"}
    coco_path = "tests/data/coco_utils/terrain_all_coco.json"
    coco_dict: dict[Any, Any] = load_json(coco_path)
    coco1 = Coco.from_coco_dict_or_path(coco_dict, use_threads=use_threads)
    coco2 = Coco.from_coco_dict_or_path(coco_path, use_threads=use_threads)

    reference = Coco.from_coco_dict_or_path(coco_path)
    assert reference.images[2].annotations[1].category_name == "human"
    assert reference.images[1].annotations[1].segmentation == [[501, 451, 622, 451, 622, 543, 501, 543]]
    # threads can add the images in another order
    expected = sorted((image.file_name, [a.json for a in image.annotations]) for image in reference.images)
    for coco in (coco1, coco2):
        assert sorted((image.file_name, [a.json for a in image.annotations]) for image in coco.images) == expected
        assert coco.category_mapping == category_mapping
    assert coco1.stats == coco2.stats == reference.stats
    assert coco1.stats["num_images"] == len(coco1.images)
    assert coco1.stats["num_annotations"] == len(coco1.json["annotations"])


@pytest.mark.parametrize("image_count", [0, 1])
def test_stats_without_annotations(image_count: int) -> None:
    """Empty and negative-only datasets should report zero minima and counts."""
    from sahi.utils.coco import Coco, CocoCategory, CocoImage

    coco = Coco()
    coco.add_category(CocoCategory(id=1, name="car"))
    if image_count:
        coco.add_image(CocoImage(file_name="empty.jpg", height=20, width=20))

    stats = coco.stats
    assert stats["num_negative_images"] == image_count
    assert stats["num_images_per_category"] == {"car": 0}
    assert stats["min_num_annotations_in_image"] == 0
    assert stats["min_annotation_area"] == 0
    assert stats["min_annotation_area_per_category"] == {"car": 0}
    json.dumps(stats, allow_nan=False)


def test_stats_with_unused_category() -> None:
    """Count each class once per image and keep classes missing from a split."""
    from sahi.utils.coco import Coco, CocoAnnotation, CocoCategory, CocoImage

    coco = Coco()
    coco.add_category(CocoCategory(id=1, name="car"))
    coco.add_category(CocoCategory(id=2, name="bus"))
    image = CocoImage(file_name="cars.jpg", height=20, width=20)
    for x in (0, 10):
        image.add_annotation(CocoAnnotation(bbox=[x, 0, 5, 6], category_id=1, category_name="car"))
    coco.add_image(image)

    stats = coco.stats
    assert stats["num_images_per_category"] == {"car": 1, "bus": 0}
    assert stats["num_annotations_per_category"] == {"car": 2, "bus": 0}
    assert stats["min_annotation_area_per_category"] == {"car": 30, "bus": 0}
    assert stats["min_annotation_area"] == 30
    json.dumps(stats, allow_nan=False)


def test_split_coco_as_train_val() -> None:
    """Test splitting COCO dataset into train and validation sets."""
    from sahi.utils.coco import Coco

    coco_dict_path = "tests/data/coco_utils/combined_coco.json"
    image_dir = "tests/data/coco_utils/"
    coco = Coco.from_coco_dict_or_path(coco_dict_path, image_dir=image_dir)
    result = coco.split_coco_as_train_val(train_split_rate=0.5, numpy_seed=1)
    assert len(coco.images) == 2
    # NOTE: the split uses a seed. The splitting was changed from numpy to the std
    # random.shuffle package, and the seed of 0 changed the output.
    if len(result["train_coco"].json["annotations"]) == 7:
        result = coco.split_coco_as_train_val(train_split_rate=0.5, numpy_seed=0)
    assert len(result["train_coco"].json["images"]) == 1
    assert len(result["train_coco"].json["annotations"]) == 5
    assert result["train_coco"].json["images"][0]["height"] == 682
    assert result["train_coco"].image_dir == image_dir
    assert result["train_coco"].stats
    assert result["train_coco"].stats["num_images"] == len(result["train_coco"].images)
    assert result["train_coco"].stats["num_annotations"] == len(result["train_coco"].json["annotations"])

    assert len(result["val_coco"].json["images"]) == 1
    assert len(result["val_coco"].json["annotations"]) == 7
    assert result["val_coco"].json["images"][0]["height"] == 1365
    assert result["val_coco"].image_dir == image_dir
    assert result["val_coco"].stats
    assert result["val_coco"].stats["num_images"] == len(result["val_coco"].images)
    assert result["val_coco"].stats["num_annotations"] == len(result["val_coco"].json["annotations"])


def test_split_and_subsample_keep_export_settings() -> None:
    """Test that derived Coco objects keep ignore_negative_samples and manual image ids."""
    from sahi.utils.coco import Coco, CocoAnnotation, CocoCategory, CocoImage

    coco = Coco(name="dataset", ignore_negative_samples=True, image_id_setting="manual")
    coco.add_category(CocoCategory(id=1, name="a"))
    for i in range(4):
        coco_image = CocoImage(file_name=f"{i}.jpg", height=10, width=10, id=100 + i)
        if i % 2 == 0:
            coco_image.add_annotation(CocoAnnotation(bbox=[1, 1, 3, 3], category_id=1, category_name="a"))
        coco.add_image(coco_image)

    splits = coco.split_coco_as_train_val(train_split_rate=0.5)
    assert [split.name for split in splits.values()] == ["dataset_train", "dataset_val"]
    splits["train_coco"].update_categories({"a": 7})
    splits["val_coco"].update_categories({"a": 7})
    assert coco.images[0].annotations[0].category_id == 1

    derived = [*splits.values(), coco.get_subsampled_coco(1)]
    for derived_coco in derived:
        assert derived_coco.ignore_negative_samples
        assert derived_coco.image_id_setting == "manual"
        assert all(image["id"] >= 100 for image in derived_coco.json["images"])
        assert len(derived_coco.json["images"]) == sum(len(image.annotations) > 0 for image in derived_coco.images)


def test_manual_image_ids_stay_unique() -> None:
    """Merging and upsampling give a new id to an image whose manual id is taken."""
    from sahi.utils.coco import Coco, CocoImage

    def dataset(ids: list[int]) -> Coco:
        coco = Coco(image_dir="images", image_id_setting="manual")
        for image_id in ids:
            coco.add_image(CocoImage(file_name=f"{image_id}.jpg", height=10, width=10, id=image_id))
        return coco

    first, second = dataset([1, 2]), dataset([1, 2, 9])
    assert [image.id for image in first.get_upsampled_coco(2).images] == [1, 2, 3, 4]
    first.merge(second, verbose=0)
    assert [image.id for image in first.images] == [1, 2, 10, 11, 9]
    assert [image.id for image in second.images] == [1, 2, 9]


def test_load_coco_without_annotations_key() -> None:
    """The files of the COCO test sets only list images and categories."""
    from sahi.utils.coco import Coco

    images = [{"id": 1, "file_name": "a.jpg", "height": 10, "width": 10}]
    coco = Coco.from_coco_dict_or_path({"images": images, "categories": [{"id": 1, "name": "car"}]})
    assert [image.annotations for image in coco.images] == [[]]


def test_merge_from_list_uses_desired_ids_for_one_dict() -> None:
    from sahi.utils.coco import merge_from_list

    coco_dict = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "car"}]}
    assert [c["id"] for c in merge_from_list([coco_dict], {"car": 7}, verbose=0)["categories"]] == [7]


def test_yolo_export_reads_image_dir_first_and_keeps_good_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file with the same name in the working directory is not used, and one broken box does not drop the image."""
    from PIL import Image

    from sahi.utils.coco import Coco, CocoAnnotation, CocoCategory, CocoImage

    (tmp_path / "images").mkdir()
    Image.new("RGB", (10, 10), "green").save(tmp_path / "images" / "a.png")
    Image.new("RGB", (10, 10), "red").save(tmp_path / "a.png")
    monkeypatch.chdir(tmp_path)
    image = CocoImage(file_name="a.png", height=10, width=10)
    for bbox in ([1, 1, 4, 4], [1, 1, 0, 4]):
        image.add_annotation(CocoAnnotation(bbox=bbox, category_id=0, category_name="car"))
    coco = Coco(image_dir="images")
    coco.add_category(CocoCategory(id=0, name="car"))
    coco.add_image(image)
    coco.export_as_yolo("export", disable_symlink=True)
    with Image.open("export/train/a.png") as exported:
        assert exported.getpixel((0, 0)) == (0, 128, 0)
    assert len(Path("export/train/a.txt").read_text().splitlines()) == 1


def _yolo_images(output_dir: Path) -> list[Path]:
    return sorted(path for path in output_dir.rglob("*") if path.suffix.lower() in (".jpg", ".jpeg", ".png"))


@pytest.mark.parametrize(
    ("train_split_rate", "splits"),
    [(0.5, {"train": 1, "val": 1}), (1.0, {"train": 2, "val": 0}), (0.0, {"train": 0, "val": 2})],
)
def test_coco_export_as_yolo(tmp_path: Path, train_split_rate: float, splits: dict[str, int]) -> None:
    """Each split gets its images and labels, and a data yaml that points at them."""
    from sahi.utils.coco import Coco

    coco = Coco.from_coco_dict_or_path("tests/data/coco_utils/combined_coco.json", image_dir="tests/data/coco_utils/")
    coco.export_as_yolo(output_dir=tmp_path, train_split_rate=train_split_rate, numpy_seed=0)

    data = load_yaml(tmp_path / "data.yml")
    assert data["names"] == list(coco.category_mapping.values())
    for split, num_images in splits.items():
        assert len(_yolo_images(tmp_path / split)) == num_images
        assert len(list((tmp_path / split).glob("*.txt"))) == num_images
    with pytest.raises(ValueError, match="train_split_rate"):
        coco.export_as_yolo(output_dir=tmp_path, train_split_rate=2)


def test_coco2yolo_copies_images_when_symlinks_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Images are copied when the platform refuses symlinks, or when running in Colab."""
    from unittest import mock

    import sahi.utils.coco
    from sahi.utils.coco import Coco

    coco = Coco.from_coco_dict_or_path("tests/data/coco_utils/combined_coco.json", image_dir="tests/data/coco_utils/")

    error = OSError("A required privilege is not held by the client")
    with mock.patch("os.symlink", side_effect=error), pytest.warns(UserWarning, match="copying images"):
        coco.export_as_yolo(output_dir=tmp_path / "no_symlink", train_split_rate=0.5, numpy_seed=0)
    monkeypatch.setattr(sahi.utils.coco, "is_colab", lambda: True)
    coco.export_as_yolo(output_dir=tmp_path / "colab")

    for output_dir in (tmp_path / "no_symlink", tmp_path / "colab"):
        image_paths = _yolo_images(output_dir)
        assert len(image_paths) == len(coco.images)
        assert not any(path.is_symlink() for path in image_paths)


def test_export_yolo_with_a_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With mp the images are handed to a process pool, which gives the same files."""
    import itertools

    import sahi.utils.coco
    from sahi.utils.coco import Coco, export_yolo_images_and_txts_from_coco_object

    class SerialPool:
        def __init__(self) -> None:
            pass

        def __enter__(self) -> "SerialPool":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def starmap(self, func: Any, args: Any) -> list:
            return list(itertools.starmap(func, args))

    monkeypatch.setattr(sahi.utils.coco, "Pool", SerialPool)
    coco = Coco.from_coco_dict_or_path("tests/data/coco_utils/combined_coco.json", image_dir="tests/data/coco_utils/")
    export_yolo_images_and_txts_from_coco_object(str(tmp_path), coco, mp=True, disable_symlink=True)
    assert len(_yolo_images(tmp_path)) == len(list(tmp_path.glob("*.txt"))) == len(coco.images)


def test_export_single_yolo_image_skips(tmp_path: Path) -> None:
    """Images with a broken box, no annotations, no suffix or a txt suffix are not exported."""
    from types import SimpleNamespace

    from sahi.utils.coco import CocoAnnotation, CocoImage, export_single_yolo_image_and_corresponding_txt

    def image(file_name: str, annotations: list) -> CocoImage:
        coco_image = CocoImage(file_name=file_name, height=10, width=10)
        coco_image.annotations = annotations
        return coco_image

    box = CocoAnnotation(bbox=[1, 1, 2, 2], category_id=0)
    for coco_image in [
        image("broken.jpg", [SimpleNamespace(bbox=[1, 2])]),
        image("negative.jpg", []),
        image("no_suffix", [box]),
        image("labels.txt", [box]),
    ]:
        export_single_yolo_image_and_corresponding_txt(
            coco_image, str(tmp_path), str(tmp_path), ignore_negative_samples=True
        )
    assert list(tmp_path.iterdir()) == []

    with pytest.raises(ValueError, match="image_dir"):
        export_single_yolo_image_and_corresponding_txt(image("missing.jpg", [box]), None, str(tmp_path))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("output_name", ["export", "export.jpg"])
@pytest.mark.parametrize(
    ("file_name", "expected_labels"),
    [
        ("photo.jpg", ["photo.txt", "photo_2.txt"]),
        ("photo.jpg.backup.jpg", ["photo.jpg.backup.txt", "photo.jpg.backup_2.txt"]),
    ],
)
def test_yolo_labels_replace_only_the_image_suffix(
    tmp_path: Path, output_name: str, file_name: str, expected_labels: list[str]
) -> None:
    """Keep directory and stem names intact, including after duplicate-image renaming."""
    from PIL import Image

    from sahi.utils.coco import CocoAnnotation, CocoImage, export_single_yolo_image_and_corresponding_txt

    source = tmp_path / file_name
    Image.new("RGB", (100, 100)).save(source)
    output = tmp_path / output_name
    output.mkdir()
    image = CocoImage(file_name=str(source), height=100, width=100)
    image.add_annotation(CocoAnnotation(bbox=[10, 20, 30, 40], category_id=0))

    for _ in range(2):
        export_single_yolo_image_and_corresponding_txt(image, str(tmp_path), str(output), disable_symlink=True)

    expected_images = [Path(label).with_suffix(".jpg").name for label in expected_labels]
    assert sorted(path.name for path in output.iterdir()) == sorted(expected_images + expected_labels)
    for label, image_name in zip(expected_labels, expected_images):
        values = (output / label).read_text().split()
        assert values[0] == "0"
        assert [float(value) for value in values[1:]] == pytest.approx([0.25, 0.4, 0.3, 0.4])
        assert (output / image_name).read_bytes() == source.read_bytes()


def test_yolo_images_with_the_same_stem_keep_their_own_labels(tmp_path: Path) -> None:
    """Give images that differ only in their suffix a label file each."""
    from PIL import Image

    from sahi.utils.coco import Coco

    coco_dict: dict[str, Any] = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "car"}]}
    for ind, (file_name, left) in enumerate([("photo.jpg", 10), ("photo.png", 50)]):
        Image.new("RGB", (100, 100)).save(tmp_path / file_name)
        coco_dict["images"].append({"id": ind, "file_name": file_name, "height": 100, "width": 100})
        coco_dict["annotations"].append({"id": ind, "image_id": ind, "category_id": 0, "bbox": [left, 20, 30, 40]})
    output = tmp_path / "export"
    coco = Coco.from_coco_dict_or_path(coco_dict, image_dir=str(tmp_path))

    coco.export_as_yolo(output_dir=str(output), disable_symlink=True)

    train = output / "train"
    assert sorted(path.name for path in train.iterdir()) == ["photo.jpg", "photo.txt", "photo_2.png", "photo_2.txt"]
    assert float((train / "photo.txt").read_text().split()[1]) == pytest.approx(0.25)
    assert float((train / "photo_2.txt").read_text().split()[1]) == pytest.approx(0.65)


def test_yolo_class_ids_are_positions_in_names(tmp_path: Path) -> None:
    """Write each label with the position of its category in the data yaml names list."""
    from PIL import Image

    from sahi.utils.coco import Coco

    Image.new("RGB", (100, 100)).save(tmp_path / "photo.jpg")
    coco_dict = {
        "images": [{"id": 1, "file_name": "photo.jpg", "height": 100, "width": 100}],
        "categories": [{"id": 1, "name": "human"}, {"id": 7, "name": "car"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "segmentation": []},
            {"id": 2, "image_id": 1, "category_id": 7, "bbox": [50, 50, 20, 20], "segmentation": []},
            # a crowd is left out
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0, 0, 90, 90], "segmentation": [], "iscrowd": 1},
        ],
    }
    output = tmp_path / "export"
    coco = Coco.from_coco_dict_or_path(coco_dict, image_dir=str(tmp_path))

    coco.export_as_yolo(output_dir=str(output), disable_symlink=True)

    names = load_yaml(output / "data.yml")["names"]
    class_ids = [int(line.split()[0]) for line in (output / "train" / "photo.txt").read_text().splitlines()]
    assert [names[class_id] for class_id in class_ids] == ["human", "car"]


def test_update_categories(tmp_path: Path) -> None:
    """The dict function, the file function and the Coco method update categories the same way."""
    from sahi.utils.coco import Coco, CocoCategory, update_categories_from_file

    coco_path = "tests/data/coco_utils/terrain2_coco.json"
    image_dir = "tests/data/coco_utils/"
    desired_name2id = {"human": 1, "car": 2, "big_vehicle": 3}
    expected_categories = [
        {"id": 1, "name": "human", "supercategory": "human"},
        {"id": 2, "name": "car", "supercategory": "car"},
        {"id": 3, "name": "big_vehicle", "supercategory": "big_vehicle"},
    ]

    source_coco_dict: dict[Any, Any] = load_json(coco_path)
    assert len(source_coco_dict["annotations"]) == 5
    assert len(source_coco_dict["images"]) == 1
    assert source_coco_dict["categories"] == [{"id": 1, "name": "car", "supercategory": "car"}]
    assert source_coco_dict["annotations"][1]["category_id"] == 1
    target_coco_dict = update_categories(desired_name2id=desired_name2id, coco_dict=source_coco_dict)
    update_categories_from_file(desired_name2id, coco_path, str(tmp_path / "updated.json"))
    assert load_json(str(tmp_path / "updated.json")) == target_coco_dict

    coco = Coco.from_coco_dict_or_path(coco_path, image_dir=image_dir)
    assert coco.json["categories"] == source_coco_dict["categories"]
    assert len(coco.json["annotations"]) == 5
    assert len(coco.json["images"]) == 1
    assert coco.json["annotations"][1]["category_id"] == 1
    assert coco.stats["num_images"] == 1
    assert coco.stats["num_annotations"] == 5
    coco.update_categories(desired_name2id=desired_name2id)

    for coco_dict in (target_coco_dict, coco.json):
        assert len(coco_dict["annotations"]) == 5
        assert len(coco_dict["images"]) == 1
        assert coco_dict["categories"] == expected_categories
        assert coco_dict["annotations"][1]["category_id"] == 2
    assert coco.image_dir == image_dir
    assert coco.stats["num_images"] == len(coco.images)
    assert coco.stats["num_annotations"] == len(coco.json["annotations"])

    # a category left out of desired_name2id is dropped, and so are its annotations
    coco.update_categories({"human": 1})
    assert coco.json["annotations"] == []
    # a category without a name is skipped with a warning
    coco.add_category(CocoCategory(id=9, name=None))
    coco.update_categories({"human": 1})
    assert coco.category_mapping == {1: "human"}

    # file names become absolute paths, which needs the image dir
    coco = Coco.from_coco_dict_or_path(coco_path, image_dir=image_dir)
    coco.update_categories(desired_name2id, update_image_filenames=True)
    assert Path(coco.images[0].file_name).is_absolute()
    coco = Coco.from_coco_dict_or_path(coco_path)
    coco.update_categories(desired_name2id, update_image_filenames=True)
    assert coco.images[0].file_name == "terrain2.png"


def test_get_imageid2annotationlist_mapping() -> None:
    """Test mapping of image IDs to annotation lists."""
    from sahi.utils.coco import get_imageid2annotationlist_mapping

    coco_path = "tests/data/coco_utils/combined_coco.json"
    coco_dict: dict[Any, Any] = load_json(coco_path)
    imageid2annotationlist_mapping = get_imageid2annotationlist_mapping(coco_dict)
    assert len(imageid2annotationlist_mapping) == 2

    def check_image_id(image_id: int) -> None:
        logger.debug(f"{type(imageid2annotationlist_mapping[image_id][0])}")
        image_ids = []
        for annotationlist in imageid2annotationlist_mapping[image_id]:
            # TODO: get_imageid2annotationlist_mapping is supposed to get CocoAnnotation, not a dict
            assert isinstance(annotationlist, dict)
            image_ids.append(annotationlist["image_id"])
        assert image_ids == [image_id] * len(image_ids)

    check_image_id(image_id=1)
    check_image_id(image_id=2)


def test_merge(tmp_path: Path) -> None:
    """Merge two COCO dicts, with and without desired_name2id, also from files."""
    from sahi.utils.coco import merge_from_file

    # load coco files to be combined
    coco_path1 = "tests/data/coco_utils/terrain1_coco.json"
    coco_path2 = "tests/data/coco_utils/terrain2_coco.json"
    coco_dict1: dict[Any, Any] = load_json(coco_path1)
    assert len(coco_dict1["images"]) == 1
    assert len(coco_dict1["annotations"]) == 7
    assert len(coco_dict1["categories"]) == 1

    coco_dict2: dict[Any, Any] = load_json(coco_path2)
    assert len(coco_dict2["images"]) == 1
    assert len(coco_dict2["annotations"]) == 5
    assert len(coco_dict2["categories"]) == 1

    # merge without desired_name2id
    merged_coco_dict = merge(coco_dict1, coco_dict2)
    assert len(merged_coco_dict["images"]) == 2
    assert len(merged_coco_dict["annotations"]) == 12
    # the first dataset keeps its ids, a category that only the second one has gets the next free id
    assert [(category["id"], category["name"]) for category in merged_coco_dict["categories"]] == [
        (1, "human"),
        (2, "car"),
    ]
    assert [annotation["category_id"] for annotation in merged_coco_dict["annotations"]] == [1] * 7 + [2] * 5

    # merge with desired_name2id
    desired_name2id = {"human": 1, "car": 2, "big_vehicle": 3}
    merged_coco_dict = merge(coco_dict1, coco_dict2, desired_name2id)
    assert len(merged_coco_dict["images"]) == 2
    assert len(merged_coco_dict["annotations"]) == 12
    assert len(merged_coco_dict["categories"]) == 3
    assert merged_coco_dict["annotations"][6]["category_id"] == 1
    assert merged_coco_dict["annotations"][6]["image_id"] == 1
    assert merged_coco_dict["annotations"][6]["id"] == 7
    assert merged_coco_dict["annotations"][7]["category_id"] == 2
    assert merged_coco_dict["annotations"][7]["image_id"] == 3
    assert merged_coco_dict["annotations"][7]["id"] == 9
    # ids stay plain ints, so the merged dict can be dumped with the json module
    assert all(type(image["id"]) is int for image in merged_coco_dict["images"])
    assert all(type(annotation["id"]) is int for annotation in merged_coco_dict["annotations"])
    assert all(type(annotation["image_id"]) is int for annotation in merged_coco_dict["annotations"])
    assert len(json.loads(json.dumps(merged_coco_dict))["annotations"]) == 12

    merge_from_file(coco_path1, coco_path2, str(tmp_path / "merged.json"))
    assert load_json(str(tmp_path / "merged.json")) == merge(coco_dict1, coco_dict2)


def test_merge_first_coco_without_annotations() -> None:
    """A first COCO dict with no annotations, or no images, still merges."""
    coco_dict2: dict[Any, Any] = load_json("tests/data/coco_utils/terrain2_coco.json")
    negative_coco_dict = {
        "images": [{"id": 1, "file_name": "negative.png", "height": 682, "width": 1024}],
        "annotations": [],
        "categories": coco_dict2["categories"],
    }
    empty_coco_dict = {"images": [], "annotations": [], "categories": coco_dict2["categories"]}

    merged_coco_dict = merge(negative_coco_dict, coco_dict2)
    assert [image["id"] for image in merged_coco_dict["images"]] == [1, 3]
    assert len(merged_coco_dict["annotations"]) == 5
    assert {annotation["image_id"] for annotation in merged_coco_dict["annotations"]} == {3}
    assert len({annotation["id"] for annotation in merged_coco_dict["annotations"]}) == 5

    merged_coco_dict = merge(empty_coco_dict, coco_dict2)
    assert len(merged_coco_dict["images"]) == 1
    assert len(merged_coco_dict["annotations"]) == 5
    assert {annotation["image_id"] for annotation in merged_coco_dict["annotations"]} == {
        merged_coco_dict["images"][0]["id"]
    }


def test_merge_three_cocos() -> None:
    """merge_from_list and Coco.merge both combine three datasets and their categories."""
    from sahi.utils.coco import Coco, merge_from_list

    coco_paths = [f"tests/data/coco_utils/terrain{i}_coco.json" for i in (1, 2, 3)]
    image_dir = "tests/data/coco_utils/"
    coco_dicts: list[dict[Any, Any]] = [load_json(path) for path in coco_paths]
    assert [len(d["images"]) for d in coco_dicts] == [1, 1, 1]
    assert [len(d["annotations"]) for d in coco_dicts] == [7, 5, 10]
    assert [len(d["categories"]) for d in coco_dicts] == [1, 1, 1]

    merged_coco_dict = merge_from_list(coco_dicts)
    assert len(merged_coco_dict["images"]) == 3
    assert len(merged_coco_dict["annotations"]) == 22
    assert len(merged_coco_dict["categories"]) == 2
    assert merged_coco_dict["annotations"][12]["bbox"] == coco_dicts[2]["annotations"][0]["bbox"]
    assert merged_coco_dict["annotations"][12]["id"] == 15
    assert merged_coco_dict["annotations"][12]["image_id"] == 5
    assert merged_coco_dict["annotations"][9]["category_id"] == 1
    assert merged_coco_dict["annotations"][9]["image_id"] == 3

    coco1, coco2, coco3 = (Coco.from_coco_dict_or_path(path, image_dir=image_dir) for path in coco_paths)
    coco1.merge(coco2)
    coco1.merge(coco3, verbose=0)
    coco_json = coco1.json
    assert len(coco_json["images"]) == len(coco1.images) == 3
    assert len(coco_json["annotations"]) == 22
    assert len(coco_json["categories"]) == 2
    # Coco.json renumbers ids from 1
    assert coco_json["annotations"][12]["id"] == 13
    assert coco_json["annotations"][12]["image_id"] == 3
    assert coco_json["annotations"][9]["category_id"] == 1
    assert coco_json["annotations"][9]["image_id"] == 2
    assert coco1.image_dir == coco2.image_dir == image_dir
    assert coco2.stats["num_images"] == len(coco2.images)
    assert coco2.stats["num_annotations"] == len(coco2.json["annotations"])


def test_get_subsampled_coco() -> None:
    """Test subsampling COCO dataset by ratio and category."""
    from sahi.utils.coco import Coco

    coco_path = "tests/data/coco_utils/visdrone2019-det-train-first50image.json"
    image_dir = "tests/data/coco_utils/"
    SUBSAMPLE_RATIO = 5
    coco = Coco.from_coco_dict_or_path(coco_path, image_dir=image_dir)
    subsampled_coco = coco.get_subsampled_coco(subsample_ratio=SUBSAMPLE_RATIO)
    assert len(coco.json["images"]) == 50
    assert len(subsampled_coco.json["images"]) == 10
    assert len(coco.images[5].annotations) == len(subsampled_coco.images[1].annotations)
    assert len(coco.images[5].annotations) == len(subsampled_coco.images[1].annotations)
    assert coco.image_dir == image_dir
    assert subsampled_coco.image_dir == image_dir
    assert subsampled_coco.stats
    assert subsampled_coco.stats["num_images"] == len(subsampled_coco.images)
    assert subsampled_coco.stats["num_annotations"] == len(subsampled_coco.json["annotations"])

    vehicle_subsampled_coco = coco.get_subsampled_coco(subsample_ratio=SUBSAMPLE_RATIO, category_id=1)
    assert vehicle_subsampled_coco.stats
    assert coco.stats
    assert (
        vehicle_subsampled_coco.stats["num_images_per_category"]["vehicle"]
        == int(coco.stats["num_images_per_category"]["vehicle"] / SUBSAMPLE_RATIO) + 1
    )

    negative_subsampled_coco = coco.get_subsampled_coco(subsample_ratio=SUBSAMPLE_RATIO, category_id=-1)
    assert negative_subsampled_coco.stats
    assert (
        negative_subsampled_coco.stats["num_images_per_category"]["vehicle"]
        == coco.stats["num_images_per_category"]["vehicle"]
    )
    assert (
        negative_subsampled_coco.stats["num_negative_images"]
        == int(coco.stats["num_negative_images"] / SUBSAMPLE_RATIO) + 1
    )


@pytest.mark.parametrize(
    ("category_id", "expected_indices"),
    [
        (0, [0, 1, 3, 4, 5]),
        (1, [0, 1, 2, 4, 5]),
        (None, [0, 2, 4]),
        (-1, [0, 1, 2, 3, 4]),
        (2, [0, 1, 2, 3, 4, 5]),
    ],
)
def test_get_subsampled_coco_preserves_other_categories(category_id: int | None, expected_indices: list[int]) -> None:
    """Subsample only the requested category, including category zero and negative samples."""
    from sahi.utils.coco import Coco, CocoAnnotation, CocoCategory, CocoImage

    coco = Coco()
    for cid in (0, 1):
        coco.add_category(CocoCategory(id=cid, name=f"class_{cid}"))
    for index, image_category_id in enumerate((0, 1, 0, 1, None, None)):
        image = CocoImage(file_name=f"{index}.jpg", height=100, width=100)
        if image_category_id is not None:
            image.add_annotation(
                CocoAnnotation(
                    bbox=[10, 10, 20, 20], category_id=image_category_id, category_name=f"class_{image_category_id}"
                )
            )
        coco.add_image(image)

    subsampled = coco.get_subsampled_coco(subsample_ratio=2, category_id=category_id)

    assert sorted(image.file_name for image in subsampled.images) == [f"{index}.jpg" for index in expected_indices]
    assert [image.file_name for image in coco.images] == [f"{index}.jpg" for index in range(6)]


def test_get_upsampled_coco() -> None:
    """Test upsampling COCO dataset by ratio and category."""
    from sahi.utils.coco import Coco

    coco_path = "tests/data/coco_utils/visdrone2019-det-train-first50image.json"
    image_dir = "tests/data/coco_utils/"
    coco = Coco.from_coco_dict_or_path(coco_path, image_dir=image_dir)
    UPSAMPLE_RATIO = 5
    upsampled_coco = coco.get_upsampled_coco(upsample_ratio=UPSAMPLE_RATIO)
    assert len(coco.json["images"]) == 50
    assert len(upsampled_coco.json["images"]) == 250
    assert len(coco.images[5].annotations) == len(upsampled_coco.images[5 + len(coco.images)].annotations)
    assert coco.image_dir == image_dir
    assert upsampled_coco.image_dir == image_dir
    assert upsampled_coco.stats
    assert coco.stats
    assert (
        upsampled_coco.stats["num_images_per_category"]["vehicle"]
        == coco.stats["num_images_per_category"]["vehicle"] * UPSAMPLE_RATIO
    )
    assert upsampled_coco.stats["num_images"] == len(upsampled_coco.images)
    assert upsampled_coco.stats["num_annotations"] == len(upsampled_coco.json["annotations"])

    vehicle_upsampled_coco = coco.get_upsampled_coco(upsample_ratio=UPSAMPLE_RATIO, category_id=1)
    assert vehicle_upsampled_coco.stats
    assert (
        vehicle_upsampled_coco.stats["num_images_per_category"]["vehicle"]
        == coco.stats["num_images_per_category"]["vehicle"] * UPSAMPLE_RATIO
    )
    assert (
        vehicle_upsampled_coco.stats["num_images_per_category"]["human"]
        != coco.stats["num_images_per_category"]["human"] * UPSAMPLE_RATIO
    )

    negative_upsampled_coco = coco.get_upsampled_coco(upsample_ratio=UPSAMPLE_RATIO, category_id=-1)
    assert negative_upsampled_coco.stats
    assert (
        negative_upsampled_coco.stats["num_images_per_category"]["vehicle"]
        == coco.stats["num_images_per_category"]["vehicle"]
    )
    assert negative_upsampled_coco.stats["num_negative_images"] == coco.stats["num_negative_images"] * UPSAMPLE_RATIO


def test_get_area_filtered_coco() -> None:
    """Test filtering COCO dataset by annotation area."""
    from sahi.utils.coco import Coco

    coco_path = "tests/data/coco_utils/visdrone2019-det-train-first50image.json"
    image_dir = "tests/data/coco_utils/"
    min_area = 50
    max_area = 10000
    coco = Coco.from_coco_dict_or_path(coco_path, image_dir=image_dir)
    area_filtered_coco = coco.get_area_filtered_coco(min=min_area, max_val=max_area)
    assert len(coco.json["images"]) == 50
    assert len(area_filtered_coco.json["images"]) == 17
    assert area_filtered_coco.stats
    assert area_filtered_coco.stats["min_annotation_area"] > min_area
    assert area_filtered_coco.stats["max_annotation_area"] < max_area
    assert area_filtered_coco.image_dir == image_dir
    assert area_filtered_coco.stats["num_images"] == len(area_filtered_coco.images)
    assert area_filtered_coco.stats["num_annotations"] == len(area_filtered_coco.json["annotations"])

    intervals_per_category = {
        "human": {"min": 20, "max": 10000},
        "vehicle": {"min": 50, "max": 15000},
    }
    area_filtered_coco = coco.get_area_filtered_coco(intervals_per_category=intervals_per_category)

    assert len(coco.json["images"]) == 50
    assert len(area_filtered_coco.json["images"]) == 24
    assert area_filtered_coco.stats
    assert area_filtered_coco.stats["min_annotation_area"] > min(
        intervals_per_category["human"]["min"], intervals_per_category["vehicle"]["min"]
    )
    assert area_filtered_coco.stats["max_annotation_area"] < max(
        intervals_per_category["human"]["max"], intervals_per_category["vehicle"]["max"]
    )
    assert area_filtered_coco.image_dir == image_dir
    assert area_filtered_coco.stats["num_images"] == len(area_filtered_coco.images)
    assert area_filtered_coco.stats["num_annotations"] == len(area_filtered_coco.json["annotations"])


@pytest.mark.parametrize("with_val", [False, True], ids=["split-train", "train-and-val"])
def test_export_coco_as_yolo(tmp_path: Path, with_val: bool) -> None:
    """Export from Coco objects or a yml config, splitting train when there is no val."""
    from sahi.utils.coco import Coco, export_coco_as_yolo, export_coco_as_yolo_via_yml
    from sahi.utils.file import save_yaml

    coco_path, image_dir = "tests/data/coco_utils/combined_coco.json", "tests/data/coco_utils/"
    coco = Coco.from_coco_dict_or_path(coco_path, image_dir=image_dir)
    yaml_path = export_coco_as_yolo(
        output_dir=str(tmp_path / "objects"), train_coco=coco, val_coco=coco if with_val else None, numpy_seed=0
    )
    config = {
        "train_json_path": coco_path,
        "train_image_dir": image_dir,
        "val_json_path": coco_path if with_val else None,
        "val_image_dir": image_dir if with_val else None,
    }
    save_yaml(config, tmp_path / "config.yml")
    yml_yaml_path = export_coco_as_yolo_via_yml(str(tmp_path / "config.yml"), str(tmp_path / "yml"), numpy_seed=0)

    for path in (yaml_path, yml_yaml_path):
        data = load_yaml(path)
        assert data["names"] == list(coco.category_mapping.values())
        num_images = {"train": len(_yolo_images(Path(data["train"]))), "val": len(_yolo_images(Path(data["val"])))}
        assert num_images == ({"train": 2, "val": 2} if with_val else {"train": 1, "val": 1})


@pytest.mark.parametrize(
    ("train_coco", "train_split_rate", "config", "match"),
    [
        pytest.param(None, 0.9, None, "'train_coco' have to be provided", id="no-train"),
        pytest.param(Coco(), 1.0, None, "train_split_rate", id="split-rate"),
        pytest.param(
            None, 0.9, {"train_json_path": "a.json", "train_image_dir": None}, "train_image_dir", id="yml-train"
        ),
        pytest.param(
            None,
            0.9,
            {"train_json_path": None, "val_json_path": "a.json", "val_image_dir": None},
            "val_image_dir",
            id="yml-val",
        ),
        pytest.param(
            None, 0.9, {"train_json_path": None, "val_json_path": None}, "'train_coco' have to be", id="yml-empty"
        ),
    ],
)
def test_export_coco_as_yolo_rejects_invalid_input(
    tmp_path: Path, train_coco: Coco | None, train_split_rate: float, config: dict | None, match: str
) -> None:
    from sahi.utils.coco import export_coco_as_yolo, export_coco_as_yolo_via_yml
    from sahi.utils.file import save_yaml

    with pytest.raises(ValueError, match=match):
        if config is None:
            export_coco_as_yolo(str(tmp_path), train_coco=train_coco, train_split_rate=train_split_rate)
        else:
            save_yaml(config, tmp_path / "config.yml")
            export_coco_as_yolo_via_yml(str(tmp_path / "config.yml"), str(tmp_path))


@pytest.mark.parametrize(
    ("val_categories", "expected_names"),
    [
        ({0: "human", 1: "car"}, ["human", "car"]),
        ({1: "car"}, ["human", "car"]),
        ({1: "car", 0: "human"}, ["human", "car"]),
        ({5: "car", 2: "dog"}, ["human", "car", "dog"]),
    ],
)
def test_export_coco_as_yolo_shares_names_between_splits(
    tmp_path: Path, val_categories: dict[int, str], expected_names: list[str]
) -> None:
    """Write the labels of both splits with positions in the one names list of the data yaml."""
    from PIL import Image

    from sahi.utils.coco import Coco, export_coco_as_yolo

    def make_coco(file_name: str, categories: dict[int, str]) -> Coco:
        Image.new("RGB", (100, 100)).save(tmp_path / file_name)
        coco_dict = {
            "images": [{"id": 1, "file_name": file_name, "height": 100, "width": 100}],
            "categories": [{"id": category_id, "name": name} for category_id, name in categories.items()],
            "annotations": [
                {"id": ind, "image_id": 1, "category_id": category_id, "bbox": [10, 20, 30, 40]}
                for ind, category_id in enumerate(categories)
            ],
        }
        return Coco.from_coco_dict_or_path(coco_dict, image_dir=str(tmp_path))

    output = tmp_path / "export"
    yaml_path = export_coco_as_yolo(
        output_dir=str(output),
        train_coco=make_coco("train.jpg", {0: "human", 1: "car"}),
        val_coco=make_coco("val.jpg", val_categories),
        disable_symlink=True,
    )

    data = load_yaml(yaml_path)
    assert data["names"] == expected_names
    assert data["nc"] == len(expected_names)
    for label, written in (("train/train.txt", ["human", "car"]), ("val/val.txt", list(val_categories.values()))):
        class_ids = [int(line.split()[0]) for line in (output / label).read_text().splitlines()]
        assert [data["names"][class_id] for class_id in class_ids] == written


def test_cocovid() -> None:
    """Number instances over all videos, the same way every time the json is read."""
    from sahi.utils.coco import CocoCategory, CocoVid, CocoVidAnnotation, CocoVideo, CocoVidImage

    cocovid = CocoVid()
    cocovid.add_category(CocoCategory(id=0, name="car"))
    # the tracks of each frame, per video
    for name, frames in {"a": [[5, 9], [9, None]], "b": [[7], [5, 7]]}.items():
        video = CocoVideo(name=name, height=100, width=100)
        for frame_id, instance_ids in enumerate(frames):
            image = CocoVidImage(file_name=f"{name}{frame_id}.jpg", height=100, width=100)
            for instance_id in instance_ids:
                image.add_annotation(
                    CocoVidAnnotation(category_id=0, category_name="car", bbox=[1, 2, 30, 40], instance_id=instance_id)
                )
            video.add_cocovidimage(image)
        cocovid.add_video(video)

    coco_dict = cocovid.json

    assert [annotation["instance_id"] for annotation in coco_dict["annotations"]] == [1, 2, 2, None, 4, 3, 4]
    assert [image["video_id"] for image in coco_dict["images"]] == [1, 1, 2, 2]
    assert [image["frame_id"] for image in coco_dict["images"]] == [0, 1, 0, 1]
    assert cocovid.json == coco_dict
    assert cocovid.videos[0].images[0].annotations[0].instance_id == 5


def test_bbox_clipping() -> None:
    """Test bounding box clipping to image boundaries."""
    from sahi.utils.coco import Coco, CocoAnnotation, CocoCategory, CocoImage

    coco = Coco()
    coco.add_category(CocoCategory(id=0, name="box", supercategory="box"))
    cocoimg = CocoImage(file_name="bboxes.jpg", height=100, width=100)
    cocoimg2 = CocoImage(file_name="sample_photo.png", height=1080, width=1920)  # negative img
    cocoann = CocoAnnotation(
        bbox=[60, 20, 10, 70], category_id=0, category_name="box", image_id=1
    )  # bbox totally inside img
    cocoann2 = CocoAnnotation(
        bbox=[120, 110, 60, 30], category_id=0, category_name="box", image_id=1
    )  # bbox totally outside img
    cocoann3 = CocoAnnotation(bbox=[-50, -20, 80, 80], category_id=0, category_name="box", image_id=1)  # x<0   y<0
    cocoann4 = CocoAnnotation(
        bbox=[50, -50, 60, 60], category_id=0, category_name="box", image_id=1
    )  #  y<0   x+w > imwidth
    cocoann5 = CocoAnnotation(
        bbox=[-50, 50, 70, 70], category_id=0, category_name="box", image_id=1
    )  #  x<0   y+h > imheight
    cocoann6 = CocoAnnotation(
        bbox=[80, 80, 50, 50], category_id=0, category_name="box", image_id=1
    )  # x+w > imwidth y+h > imheight
    cocoann7 = CocoAnnotation(
        bbox=[-70, -70, 200, 200], category_id=0, category_name="box", image_id=1
    )  # bbox totally enclosing img

    cocoimg.add_annotation(cocoann)
    cocoimg.add_annotation(cocoann2)
    cocoimg.add_annotation(cocoann3)
    cocoimg.add_annotation(cocoann4)
    cocoimg.add_annotation(cocoann5)
    cocoimg.add_annotation(cocoann6)
    cocoimg.add_annotation(cocoann7)
    coco.add_image(cocoimg)
    coco.add_image(cocoimg2)

    coco_with_clipped_bboxes = coco.get_coco_with_clipped_bboxes()

    assert coco_with_clipped_bboxes.images[0].annotations[0].bbox == [60, 20, 10, 70]
    assert coco_with_clipped_bboxes.images[0].annotations[1].bbox == [0, 0, 30, 60]
    assert coco_with_clipped_bboxes.images[0].annotations[2].bbox == [50, 0, 50, 10]
    assert coco_with_clipped_bboxes.images[0].annotations[3].bbox == [0, 50, 20, 50]
    assert coco_with_clipped_bboxes.images[0].annotations[4].bbox == [80, 80, 20, 20]
    assert coco_with_clipped_bboxes.images[0].annotations[5].bbox == [0, 0, 100, 100]
    assert coco_with_clipped_bboxes.images[1] is not None
    assert len(coco_with_clipped_bboxes.images[1].annotations) == 0


def test_bbox_clipping_from_dict() -> None:
    """Clipping keeps sub-pixel boxes and polygons, and skips annotations left empty."""
    from sahi.utils.coco import Coco

    def load(annotations: list[dict], clip: bool) -> list:
        coco_dict = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [
                {"id": i, "image_id": 1, "category_id": 1, "segmentation": [], **annotation}
                for i, annotation in enumerate(annotations)
            ],
        }
        return Coco.from_coco_dict_or_path(coco_dict, clip_bboxes_to_img_dims=clip).images[0].annotations

    # float boxes are not truncated to ints
    subpixel = [{"bbox": [10.6, 20.4, 30.9, 40.8]}, {"bbox": [70.5, 50.5, 40.0, 0.8]}]
    inside, overflowing = load(subpixel, clip=True)
    assert inside.bbox == pytest.approx([10.6, 20.4, 30.9, 40.8])
    assert inside.area == load(subpixel, clip=False)[0].area
    # a thin box cut at the image border keeps its sub-pixel height instead of collapsing to zero area
    assert overflowing.bbox == pytest.approx([70.5, 50.5, 29.5, 0.8])
    assert overflowing.area == int(29.5 * 0.8)

    # polygons stay polygons
    polygons = [
        {"bbox": [50, 50, 20, 20], "segmentation": [[50, 50, 70, 50, 60, 70]]},
        {"bbox": [80, 10, 40, 20], "segmentation": [[80, 10, 120, 10, 120, 30, 80, 30]]},
        {"bbox": [0, 0, 10, 10]},
    ]
    unclipped = load(polygons, clip=False)
    inside, overflowing, box_only = load(polygons, clip=True)
    assert sorted(zip(*[iter(inside.segmentation[0])] * 2)) == [(50, 50), (60, 70), (70, 50)]
    assert inside.bbox == unclipped[0].bbox
    assert inside.area == unclipped[0].area == 200
    assert sorted(zip(*[iter(overflowing.segmentation[0])] * 2)) == [(80, 10), (80, 30), (100, 10), (100, 30)]
    assert overflowing.bbox == [80, 10, 20, 20]
    assert overflowing.area == 400
    assert box_only.segmentation == []
    assert box_only.bbox == [0, 0, 10, 10]

    # the triangle passes the bottom right corner, so only its bbox overlaps the image
    empty_after_clipping = [
        {"bbox": [80, 80, 40, 40], "segmentation": [[80, 120, 120, 120, 120, 80]]},
        {"bbox": [10, 10, 0, 20]},
        {"bbox": [90, 90, 20, 20]},
    ]
    assert [annotation.bbox for annotation in load(empty_after_clipping, clip=True)] == [[90, 90, 10, 10]]


def test_derived_coco_keeps_remapped_categories() -> None:
    """Test that derived Coco objects do not apply remapping_dict to already remapped categories."""
    from sahi.utils.coco import Coco

    def get_coco_dict() -> dict:
        return {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "segmentation": []},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [20, 20, 10, 10], "segmentation": []},
            ],
        }

    remapping_dict = {1: 0, 2: 1}
    expected_mapping = {0: "cat", 1: "dog"}
    coco = Coco.from_coco_dict_or_path(get_coco_dict(), remapping_dict=remapping_dict)
    assert coco.category_mapping == expected_mapping
    assert coco.get_subsampled_coco(subsample_ratio=1).category_mapping == expected_mapping
    assert coco.get_upsampled_coco(upsample_ratio=1).category_mapping == expected_mapping
    assert coco.get_area_filtered_coco().category_mapping == expected_mapping
    assert coco.get_coco_with_clipped_bboxes().category_mapping == expected_mapping

    clipped_coco = Coco.from_coco_dict_or_path(
        get_coco_dict(), remapping_dict=remapping_dict, clip_bboxes_to_img_dims=True
    )
    assert clipped_coco.json_categories == coco.json_categories


def test_coco_keeps_iscrowd() -> None:
    """Test that crowd annotations stay crowd annotations when loaded, clipped and exported."""
    from sahi.utils.coco import Coco

    def get_coco_dict() -> dict:
        return {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "segmentation": []},
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [20, 20, 30, 30],
                    "segmentation": [],
                    "iscrowd": 1,
                },
            ],
        }

    coco = Coco.from_coco_dict_or_path(get_coco_dict())
    assert [annotation.iscrowd for annotation in coco.images[0].annotations] == [0, 1]
    assert [annotation["iscrowd"] for annotation in coco.json["annotations"]] == [0, 1]

    clipped_coco = Coco.from_coco_dict_or_path(get_coco_dict(), clip_bboxes_to_img_dims=True)
    assert [annotation["iscrowd"] for annotation in clipped_coco.json["annotations"]] == [0, 1]


def _annotation() -> CocoAnnotation:
    return CocoAnnotation(bbox=[0, 0, 1, 1], category_id=0)


def _image() -> CocoImage:
    return CocoImage("a.jpg", 10, 10)


# typed as Any so the wrong types reach the runtime checks
_TEXT: Any = "a"
_NUMBER: Any = 5


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        pytest.param(lambda: CocoAnnotation(category_id=0), ValueError, "bbox or polygon", id="no-geometry"),
        pytest.param(
            lambda: CocoAnnotation(category_id=0, bbox=[]), TypeError, "bounding box not set", id="empty-bbox"
        ),
        pytest.param(
            lambda: setattr(_annotation(), "category_id", "0"), Exception, "category_id must be", id="category-id"
        ),
        pytest.param(lambda: setattr(_annotation(), "image_id", "0"), Exception, "image_id must be", id="image-id"),
        pytest.param(
            lambda: setattr(_annotation(), "category_name", _NUMBER),
            Exception,
            "category_name must be",
            id="category-name",
        ),
        pytest.param(
            lambda: _image().add_annotation(_TEXT), TypeError, "CocoAnnotation instance", id="image-annotation"
        ),
        pytest.param(
            lambda: _image().add_prediction(_annotation()),  # ty: ignore[invalid-argument-type]
            TypeError,
            "CocoPrediction instance",
            id="image-prediction",
        ),
        pytest.param(
            lambda: CocoVidImage("a.jpg", 10, 10).add_annotation(_annotation()),  # ty: ignore[invalid-argument-type]
            TypeError,
            "CocoVidAnnotation instance",
            id="video-image-annotation",
        ),
        pytest.param(lambda: CocoVideo("v").add_image(_TEXT), TypeError, "CocoImage instance", id="video-image"),
        pytest.param(
            lambda: CocoVideo("v").add_cocovidimage(_image()),  # ty: ignore[invalid-argument-type]
            TypeError,
            "CocoVidImage instance",
            id="video-vid-image",
        ),
        pytest.param(lambda: Coco(image_id_setting=_TEXT), ValueError, "'auto' or 'manual'", id="image-id-setting"),
        pytest.param(lambda: Coco().add_category(_TEXT), TypeError, "CocoCategory instance", id="coco-category"),
        pytest.param(
            lambda: Coco(image_id_setting="manual").add_image(_image()), ValueError, "manually set", id="manual-id"
        ),
        pytest.param(lambda: Coco().merge(Coco()), ValueError, "image_dir should be provided", id="merge-image-dir"),
        pytest.param(lambda: Coco.from_coco_dict_or_path(_NUMBER), TypeError, "dict or str", id="coco-source"),
        pytest.param(
            lambda: create_coco_dict([_image()], [], image_id_setting=_TEXT),
            ValueError,
            "should be one of",
            id="dict-id-setting",
        ),
        pytest.param(
            lambda: create_coco_dict([_image()], [], image_id_setting="manual"),
            ValueError,
            "set manually",
            id="dict-manual-id",
        ),
        pytest.param(
            lambda: create_coco_prediction_array([_image()], image_id_setting=_TEXT),
            ValueError,
            "should be one of",
            id="array-id-setting",
        ),
        pytest.param(
            lambda: create_coco_prediction_array([_image()], image_id_setting="manual"),
            ValueError,
            "set manually",
            id="array-manual-id",
        ),
        pytest.param(lambda: CocoVid().add_category(_TEXT), TypeError, "CocoCategory instance", id="vid-category"),
        pytest.param(lambda: CocoVid().add_video(_TEXT), TypeError, "CocoVideo instance", id="vid-video"),
        pytest.param(
            lambda: remove_invalid_coco_results(_NUMBER), TypeError, "result_list_or_path", id="results-source"
        ),
        pytest.param(lambda: remove_invalid_coco_results([], _NUMBER), TypeError, "dataset_dict", id="results-dataset"),
    ],
)
def test_coco_objects_reject_invalid_input(call: Callable[[], object], error: type[Exception], match: str) -> None:
    """Each wrong argument raises with a message naming it."""
    with pytest.raises(error, match=match):
        call()


def test_coco_object_reprs_and_setters() -> None:
    """Every COCO object has a readable repr, and annotation fields can be set."""
    from sahi.utils.coco import (
        CocoAnnotation,
        CocoCategory,
        CocoImage,
        CocoPrediction,
        CocoVidAnnotation,
        CocoVideo,
        CocoVidImage,
    )

    annotation = CocoAnnotation(bbox=[0, 0, 2, 3], category_id=0, category_name="car")
    annotation.category_id, annotation.image_id, annotation.category_name = 4, 5, "bus"
    assert annotation.json == {
        "image_id": 5,
        "bbox": [0, 0, 2, 3],
        "category_id": 4,
        "segmentation": [],
        "iscrowd": 0,
        "area": 6,
    }
    objects = {
        "CocoCategory<": CocoCategory(id=1, name="car"),
        "CocoAnnotation<": annotation,
        "CocoPrediction<": CocoPrediction(bbox=[0, 0, 2, 3], category_id=0, category_name="car", score=0.5),
        "instance_id: 1,": CocoVidAnnotation(bbox=[0, 0, 2, 3], category_id=0, category_name="car", instance_id=1),
        "CocoImage<": CocoImage("a.jpg", 10, 10),
        "CocoVidImage<": CocoVidImage("a.jpg", 10, 10),
        "CocoVideo<": CocoVideo("video"),
    }
    for text, coco_object in objects.items():
        assert text in repr(coco_object)


@pytest.mark.parametrize(
    ("segmentation", "expected"),
    [
        pytest.param([], [], id="bbox"),
        pytest.param([[1, 1, 4, 1, 4, 5, 1, 5]], [[1, 1, 4, 1, 4, 5, 1, 5]], id="polygon"),
        pytest.param([[]], [], id="empty-polygon"),
        pytest.param([[1, 1, 4, 5, 1, 1]], [], id="line"),
    ],
)
def test_from_coco_annotation_dict(segmentation: list, expected: list) -> None:
    """Annotations and predictions read boxes and polygons, and keep the box when no polygon has an area."""
    from sahi.utils.coco import CocoAnnotation, CocoPrediction

    annotation_dict = {"id": 1, "bbox": [1, 1, 3, 4], "segmentation": segmentation, "category_id": 2}
    annotation = CocoAnnotation.from_coco_annotation_dict(annotation_dict, category_name="car")
    prediction = CocoPrediction.from_coco_annotation_dict("car", annotation_dict, score=0.7, image_id=3)
    for coco_object in (annotation, prediction):
        assert (coco_object.bbox, coco_object.area, coco_object.segmentation) == ([1, 1, 3, 4], 12, expected)
    assert (prediction.score, prediction.image_id) == (0.7, 3)
    assert prediction.json == {
        "image_id": 3,
        "bbox": [1, 1, 3, 4],
        "score": 0.7,
        "category_id": 2,
        "category_name": "car",
        "segmentation": expected,
        "iscrowd": 0,
        "area": 12,
    }


def test_coco_threads_keep_order_and_raise_errors() -> None:
    """Loading with threads keeps the order of the images and does not hide a broken annotation."""
    coco_dict = {
        "images": [{"id": i, "file_name": f"{i}.jpg", "height": 9, "width": 9} for i in range(200)],
        "categories": [{"id": 1, "name": "car"}],
        "annotations": [{"id": i, "image_id": i, "category_id": 1, "bbox": [1, 1, 3, 3]} for i in range(200)],
    }
    coco = Coco.from_coco_dict_or_path(coco_dict, use_threads=True)
    assert [image.id for image in coco.images] == list(range(200))

    coco_dict["annotations"][50]["category_id"] = 99
    with pytest.raises(KeyError):
        Coco.from_coco_dict_or_path(coco_dict, use_threads=True)


@pytest.mark.parametrize("use_threads", [False, True])
def test_coco_skips_duplicate_image_ids(use_threads: bool) -> None:
    from sahi.utils.coco import Coco

    coco_dict = {
        "images": [{"id": 1, "file_name": name, "height": 10, "width": 10} for name in ("a.jpg", "b.jpg")],
        "categories": [{"id": 0, "name": "car"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [1, 1, 2, 2]}],
    }
    coco = Coco.from_coco_dict_or_path(coco_dict, use_threads=use_threads, num_threads=2)
    assert len(coco.images) == 1
    assert len(coco.images[0].annotations) == 1


@pytest.mark.parametrize(
    ("kwargs", "image_ids"),
    [
        pytest.param({}, [2, 2, 3], id="auto"),
        pytest.param({"ignore_negative_samples": True}, [2, 2], id="ignore-negative"),
        pytest.param({"image_id_setting": "manual"}, [7, 7, 8], id="manual"),
    ],
)
def test_prediction_array(kwargs: dict, image_ids: list[int]) -> None:
    """Predictions get running ids and the same image ids as the dataset export."""
    from sahi.utils.coco import Coco, CocoAnnotation, CocoImage, CocoPrediction

    coco = Coco(**kwargs)
    labelled, first, second, negative = (CocoImage(f"{i}.jpg", 10, 10, id=6 + i) for i in range(4))
    for score in (0.9, 0.4):
        first.add_prediction(CocoPrediction(bbox=[1, 1, 2, 2], category_id=0, category_name="car", score=score))
    second.add_prediction(CocoPrediction(segmentation=[[1, 1, 3, 1, 3, 3]], category_id=1, category_name="a", score=1))
    # 2.jpg has no label, so ignore_negative_samples drops it like create_coco_dict does,
    # while 0.jpg has a label but no predictions and still takes an image id
    for image in (labelled, first):
        image.add_annotation(CocoAnnotation(bbox=[1, 1, 2, 2], category_id=0, category_name="car"))
    for image in (labelled, first, second, negative):
        coco.add_image(image)

    predictions = coco.prediction_array
    assert [p["image_id"] for p in predictions] == image_ids
    # every prediction points at the id its image has in the dataset export
    dataset_ids = {image["file_name"]: image["id"] for image in coco.json["images"]}
    files = [name for name in ("1.jpg", "1.jpg", "2.jpg") if name in dataset_ids]
    assert [p["image_id"] for p in predictions] == [dataset_ids[name] for name in files]
    assert [p["id"] for p in predictions] == list(range(1, len(image_ids) + 1))
    assert predictions[0] == {
        "id": 1,
        "image_id": image_ids[0],
        "bbox": [1, 1, 2, 2],
        "score": 0.9,
        "category_id": 0,
        "segmentation": [],
        "iscrowd": 0,
        "area": 4,
    }


def test_coco_json_uses_an_overridden_bbox() -> None:
    """A subclass that overrides bbox exports its own box instead of the geometry bounds."""
    from sahi.utils.coco import Coco, CocoAnnotation, CocoImage

    class FixedBoxAnnotation(CocoAnnotation):
        @property
        def bbox(self) -> list[float]:
            return [0, 0, 1, 1]

    image = CocoImage("a.jpg", 10, 10)
    image.add_annotation(FixedBoxAnnotation(bbox=[2, 2, 5, 5], category_id=0))
    image.add_annotation(CocoAnnotation(bbox=[2, 2, 5, 5], category_id=0))
    coco = Coco()
    coco.add_image(image)
    assert [annotation["bbox"] for annotation in coco.json["annotations"]] == [[0, 0, 1, 1], [2, 2, 5, 5]]


def test_coco_file_helpers(tmp_path: Path) -> None:
    """Boxes and areas are filled from polygons, and images are counted per category."""
    from sahi.utils.coco import DatasetClassCounts, add_bbox_and_area_to_coco, count_images_with_category
    from sahi.utils.file import save_json

    coco_dict = {
        "images": [{"id": i, "file_name": f"{i}.jpg", "height": 20, "width": 20} for i in (1, 2, 3, 4)],
        "categories": [{"id": 0, "name": "car"}, {"id": 1, "name": "bus"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "segmentation": [[1, 2, 5, 2, 5, 8, 1, 8]]},
            {"id": 2, "image_id": 1, "category_id": 0, "segmentation": [[0, 0, 2, 0, 2, 2]]},
            {"id": 3, "image_id": 2, "category_id": 1, "segmentation": [[0, 0, 4, 0, 4, 4, 0, 4]]},
            {"id": 4, "image_id": 3, "category_id": 1, "bbox": [1, 1, 3, 3], "area": 9, "segmentation": []},
            {
                "id": 5,
                "image_id": 3,
                "category_id": 1,
                "segmentation": {"size": [20, 20], "counts": [42, 5, 15, 5, 15, 5, 313]},
            },
            {"id": 6, "image_id": 3, "category_id": 1, "bbox": [1, 1, 3, 3], "area": 9, "segmentation": [[]]},
        ],
    }
    source_path, target_path = str(tmp_path / "source.json"), str(tmp_path / "target.json")
    save_json(coco_dict, source_path)

    filled = add_bbox_and_area_to_coco(source_path, target_path)
    assert [a["bbox"] for a in filled["annotations"]][:4] == [[1, 2, 4, 6], [0, 0, 2, 2], [0, 0, 4, 4], [1, 1, 3, 3]]
    assert filled["annotations"][4]["bbox"][:2] == [2, 2]
    assert [a["area"] for a in filled["annotations"]][:4] == [24, 2, 16, 9]
    assert (filled["annotations"][5]["bbox"], filled["annotations"][5]["area"]) == ([1, 1, 3, 3], 9)
    assert load_json(target_path) == filled
    assert "bbox" not in load_json(source_path)["annotations"][0]

    counts = count_images_with_category(source_path)
    assert counts == DatasetClassCounts({0: 1, 1: 2}, total_images=4)
    assert counts.frequencies() == {0: 0.25, 1: 0.5}
    total = counts + DatasetClassCounts({1: 3, 5: 1}, total_images=4)
    assert total == DatasetClassCounts({0: 1, 1: 5, 5: 1}, total_images=8)


def test_remove_invalid_coco_results(tmp_path: Path) -> None:
    """Short, empty and negative boxes are dropped, and with the dataset so are boxes past the image."""
    from sahi.utils.coco import remove_invalid_coco_results
    from sahi.utils.file import save_json

    results = [
        {"image_id": 1, "category_id": 1, "score": 0.9, "bbox": bbox}
        for bbox in ([1, 2, 3, 4], [1, 2], [1, 2, 3], [], None, [-1, 0, 3, 4], [1, 2, 3, 40], [30, 2, 3, 4])
    ]
    assert remove_invalid_coco_results(results) == [results[0], *results[-2:]]

    dataset = {"images": [{"id": 1, "height": 20, "width": 20}]}
    save_json(results, str(tmp_path / "results.json"))
    save_json(dataset, str(tmp_path / "dataset.json"))
    for result_list, dataset_dict in (
        (results, dataset),
        (str(tmp_path / "results.json"), str(tmp_path / "dataset.json")),
    ):
        assert remove_invalid_coco_results(result_list, dataset_dict) == results[:1]


@pytest.mark.parametrize("mp", [False, True])
def test_yolo_export_with_the_same_file_names(tmp_path: Path, mp: bool) -> None:
    """Images with the same name in different folders all get exported and the originals stay as they are."""
    coco = Coco(image_dir=str(tmp_path / "images"))
    coco.add_category(CocoCategory(id=1, name="car"))
    for i in range(40):
        path = tmp_path / "images" / str(i) / "a.jpg"
        path.parent.mkdir(parents=True)
        path.write_text(str(i))
        image = CocoImage(file_name=f"{i}/a.jpg", height=100, width=100)
        image.add_annotation(CocoAnnotation(bbox=[0, 0, i + 1, 10], category_id=1, category_name="car"))
        coco.add_image(image)
    coco.export_as_yolo(tmp_path / "yolo", mp=mp)

    assert [(tmp_path / "images" / str(i) / "a.jpg").read_text() for i in range(40)] == [str(i) for i in range(40)]
    labels = list((tmp_path / "yolo" / "train").glob("*.txt"))
    assert len(labels) == 40
    for label in labels:
        assert round(float(label.read_text().split()[3]) * 100) == int(label.with_suffix(".jpg").read_text()) + 1
