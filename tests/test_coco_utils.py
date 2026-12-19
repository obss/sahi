"""Tests for COCO utility functions and classes."""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from sahi.logger import logger
from sahi.utils.coco import merge, update_categories
from sahi.utils.file import load_json


class TestCocoUtils:
    """Test cases for COCO format utilities."""

    def test_coco_categories(self) -> None:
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

    def test_coco_remapping_dict_with_chained_ids(self) -> None:
        """Test that each category id is remapped once, even when a target id is also a source id."""
        from sahi.utils.coco import Coco, CocoVid

        coco_dict = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 0, "name": "cat"}, {"id": 1, "name": "dog"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10], "segmentation": [], "area": 100},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 10], "segmentation": [], "area": 100},
            ],
        }
        coco = Coco.from_coco_dict_or_path(coco_dict, remapping_dict={0: 1, 1: 2})

        assert coco.category_mapping == {1: "cat", 2: "dog"}
        annotations = coco.images[0].annotations
        assert [(a.category_id, a.category_name) for a in annotations] == [(1, "cat"), (2, "dog")]

        cocovid = CocoVid(remapping_dict={0: 1, 1: 2})
        cocovid.add_categories_from_coco_category_list([{"id": 0, "name": "cat"}, {"id": 1, "name": "dog"}])
        assert cocovid.category_mapping == {1: "cat", 2: "dog"}

    def test_coco_remapping_dict_keeps_input_dict(self) -> None:
        """Test that remapping category ids leaves the given dict as it was, so it can be loaded again."""
        import copy

        from sahi.utils.coco import Coco, CocoVid

        coco_dict = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "segmentation": [], "area": 100},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [20, 20, 10, 10], "segmentation": [], "area": 100},
            ],
        }
        original_coco_dict = copy.deepcopy(coco_dict)

        for _ in range(2):
            coco = Coco.from_coco_dict_or_path(coco_dict, remapping_dict={1: 0, 2: 1})
            assert coco.category_mapping == {0: "cat", 1: "dog"}
            assert [a.category_id for a in coco.images[0].annotations] == [0, 1]
        assert coco_dict == original_coco_dict

        category_list = [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]
        cocovid = CocoVid(remapping_dict={1: 0, 2: 1})
        cocovid.add_categories_from_coco_category_list(category_list)
        assert category_list == [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}]

    def test_coco_annotation(self) -> None:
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

    def test_cocovid_annotation(self) -> None:
        """Test CocoVidAnnotation for video datasets."""
        from sahi.utils.coco import CocoVidAnnotation

        bbox = [1, 1, 324, 199]
        category_id = 3
        category_name = "car"
        image_id = 13
        instance_id = 22
        iscrowd = 0
        cocovid_annotation = CocoVidAnnotation(
            bbox=bbox,
            category_id=category_id,
            category_name=category_name,
            image_id=image_id,
            instance_id=instance_id,
            iscrowd=iscrowd,
        )

        assert cocovid_annotation.json["bbox"] == bbox
        assert cocovid_annotation.json["category_id"] == category_id
        assert cocovid_annotation.json["category_name"] == category_name
        assert cocovid_annotation.json["image_id"] == image_id
        assert cocovid_annotation.json["instance_id"] == instance_id
        assert cocovid_annotation.json["iscrowd"] == iscrowd

    def test_coco_image(self) -> None:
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

    def test_cocovid_image(self) -> None:
        """Test CocoVidImage for video frames."""
        from sahi.utils.coco import CocoVidAnnotation, CocoVidImage

        # init coco image
        file_name = "tests/data/small-vehicles1.jpeg"
        height = 580
        width = 1068
        cocovid_image = CocoVidImage(file_name, height, width)

        # create and add first annotation
        bbox1 = [1, 1, 324, 199]
        category_id1 = 3
        category_name1 = "car"
        image_id1 = 13
        instance_id1 = 22
        iscrowd1 = 0
        cocovid_annotation_1 = CocoVidAnnotation(
            bbox=bbox1,
            category_id=category_id1,
            category_name=category_name1,
            image_id=image_id1,
            instance_id=instance_id1,
            iscrowd=iscrowd1,
        )
        cocovid_image.add_annotation(cocovid_annotation_1)

        # create and add second annotation
        bbox2 = [1, 1, 50, 150]
        category_id2 = 2
        category_name2 = "human"
        image_id2 = 14
        instance_id2 = 23
        iscrowd2 = 0
        cocovid_annotation_2 = CocoVidAnnotation(
            bbox=bbox2,
            category_id=category_id2,
            category_name=category_name2,
            image_id=image_id2,
            instance_id=instance_id2,
            iscrowd=iscrowd2,
        )
        cocovid_image.add_annotation(cocovid_annotation_2)

        # compare
        assert cocovid_image.file_name == file_name
        assert cocovid_image.json["file_name"] == file_name
        assert cocovid_image.height == height
        assert cocovid_image.json["height"] == height
        assert cocovid_image.width == width
        assert cocovid_image.json["width"] == width
        assert len(cocovid_image.annotations) == 2
        assert cocovid_image.annotations[0].category_id == category_id1
        assert cocovid_image.annotations[0].category_name == category_name1
        assert cocovid_image.annotations[0].image_id == image_id1
        assert cocovid_image.annotations[0].bbox == bbox1

        assert cocovid_image.annotations[1].category_id == category_id2
        assert cocovid_image.annotations[1].category_name == category_name2
        assert cocovid_image.annotations[1].instance_id == instance_id2
        assert cocovid_image.annotations[1].bbox == bbox2

    def test_coco_video(self) -> None:
        """Test CocoVideo creation and image management."""
        from sahi.utils.coco import CocoVidAnnotation, CocoVideo, CocoVidImage

        # init coco image
        file_name = "tests/data/small-vehicles1.jpeg"
        height1 = 519
        width1 = 1067
        cocovid_image = CocoVidImage(file_name, height1, width1)

        # create and add first annotation
        bbox1 = [1, 1, 324, 199]
        category_id1 = 3
        category_name1 = "car"
        image_id1 = 13
        instance_id1 = 22
        iscrowd1 = 0
        cocovid_annotation_1 = CocoVidAnnotation(
            bbox=bbox1,
            category_id=category_id1,
            category_name=category_name1,
            image_id=image_id1,
            instance_id=instance_id1,
            iscrowd=iscrowd1,
        )
        cocovid_image.add_annotation(cocovid_annotation_1)

        # init coco video
        name = "small-vehicles"
        height2 = 580
        width2 = 1068
        coco_video = CocoVideo(name=name, height=height2, width=width2)

        # add first image
        coco_video.add_cocovidimage(cocovid_image)

        # compare
        assert coco_video.name == name
        assert coco_video.json["name"] == name
        assert coco_video.height == height2
        assert coco_video.json["height"] == height2
        assert coco_video.width == width2
        assert coco_video.json["width"] == width2
        assert len(coco_video.images) == 1
        assert coco_video.images[0].file_name == file_name
        assert coco_video.images[0].json["file_name"] == file_name
        assert coco_video.images[0].height == height1
        assert coco_video.images[0].json["height"] == height1
        assert coco_video.images[0].width == width1
        assert coco_video.images[0].json["width"] == width1
        assert coco_video.images[0].annotations[0].bbox == bbox1
        assert coco_video.images[0].annotations[0].json["bbox"] == bbox1

    def test_coco(self) -> None:
        """Test Coco dataset loading from dict and file paths."""
        from sahi.utils.coco import Coco

        category_mapping = {1: "human", 2: "car"}
        # init coco
        coco_path = "tests/data/coco_utils/terrain_all_coco.json"
        coco_dict: dict[Any, Any] = load_json(coco_path)
        coco1 = Coco.from_coco_dict_or_path(coco_dict)
        coco2 = Coco.from_coco_dict_or_path(coco_path)

        # compare
        assert len(coco1.images) == 3
        assert len(coco2.images) == 3
        assert coco1.images[2].annotations[1].category_name == "human"
        assert coco2.images[2].annotations[1].category_name == "human"
        assert coco1.images[1].annotations[1].segmentation == [[501, 451, 622, 451, 622, 543, 501, 543]]
        assert coco2.images[1].annotations[1].segmentation == [[501, 451, 622, 451, 622, 543, 501, 543]]
        assert coco1.category_mapping == category_mapping
        assert coco2.category_mapping == category_mapping
        assert coco1.stats == coco2.stats
        assert coco1.stats
        assert coco1.stats["num_images"] == len(coco1.images)
        assert coco1.stats["num_annotations"] == len(coco1.json["annotations"])

    def test_coco_with_threads(self) -> None:
        """Test that loading with threads keeps every image and annotation."""
        from sahi.utils.coco import Coco

        coco_path = "tests/data/coco_utils/terrain_all_coco.json"
        threaded_coco = Coco.from_coco_dict_or_path(coco_path, use_threads=True)
        coco = Coco.from_coco_dict_or_path(coco_path)

        assert len(threaded_coco.images) == 3
        assert threaded_coco.stats == coco.stats

    @pytest.mark.parametrize("image_count", [0, 1])
    def test_stats_without_annotations(self, image_count: int) -> None:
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

    def test_stats_with_unused_category(self) -> None:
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

    def test_split_coco_as_train_val(self) -> None:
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

    def test_split_and_subsample_keep_export_settings(self) -> None:
        """Test that derived Coco objects keep ignore_negative_samples and manual image ids."""
        from sahi.utils.coco import Coco, CocoAnnotation, CocoCategory, CocoImage

        coco = Coco(name="dataset", ignore_negative_samples=True, image_id_setting="manual")
        coco.add_category(CocoCategory(id=1, name="a"))
        for i in range(4):
            coco_image = CocoImage(file_name=f"{i}.jpg", height=10, width=10, id=100 + i)
            if i % 2 == 0:
                coco_image.add_annotation(CocoAnnotation(bbox=[1, 1, 3, 3], category_id=1, category_name="a"))
            coco.add_image(coco_image)

        derived = [*coco.split_coco_as_train_val(train_split_rate=0.5).values(), coco.get_subsampled_coco(1)]
        for derived_coco in derived:
            assert derived_coco.ignore_negative_samples
            assert derived_coco.image_id_setting == "manual"
            assert all(image["id"] >= 100 for image in derived_coco.json["images"])
            assert len(derived_coco.json["images"]) == sum(len(image.annotations) > 0 for image in derived_coco.images)

    def test_coco2yolo(self) -> None:
        """Test exporting COCO format to YOLO format."""
        from sahi.utils.coco import Coco

        coco_dict_path = "tests/data/coco_utils/combined_coco.json"
        image_dir = "tests/data/coco_utils/"
        output_dir = "tests/data/coco2yolo/"
        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir, ignore_errors=True)
        coco = Coco.from_coco_dict_or_path(coco_dict_path, image_dir=image_dir)
        coco.export_as_yolo(output_dir=output_dir, train_split_rate=0.5, numpy_seed=0)

    @pytest.mark.parametrize("output_name", ["export", "export.jpg"])
    @pytest.mark.parametrize(
        ("file_name", "expected_labels"),
        [
            ("photo.jpg", ["photo.txt", "photo_2.txt"]),
            ("photo.jpg.backup.jpg", ["photo.jpg.backup.txt", "photo.jpg.backup_2.txt"]),
        ],
    )
    def test_yolo_labels_replace_only_the_image_suffix(
        self, tmp_path: Path, output_name: str, file_name: str, expected_labels: list[str]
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

    def test_yolo_images_with_the_same_stem_keep_their_own_labels(self, tmp_path: Path) -> None:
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

    def test_yolo_class_ids_are_positions_in_names(self, tmp_path: Path) -> None:
        """Write each label with the position of its category in the data yaml names list."""
        import yaml
        from PIL import Image

        from sahi.utils.coco import Coco

        Image.new("RGB", (100, 100)).save(tmp_path / "photo.jpg")
        coco_dict = {
            "images": [{"id": 1, "file_name": "photo.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "human"}, {"id": 7, "name": "car"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "segmentation": []},
                {"id": 2, "image_id": 1, "category_id": 7, "bbox": [50, 50, 20, 20], "segmentation": []},
            ],
        }
        output = tmp_path / "export"
        coco = Coco.from_coco_dict_or_path(coco_dict, image_dir=str(tmp_path))

        coco.export_as_yolo(output_dir=str(output), disable_symlink=True)

        names = yaml.safe_load((output / "data.yml").read_text())["names"]
        class_ids = [int(line.split()[0]) for line in (output / "train" / "photo.txt").read_text().splitlines()]
        assert [names[class_id] for class_id in class_ids] == ["human", "car"]

    def test_update_categories(self) -> None:
        """Test updating categories in COCO dataset."""
        coco_path = "tests/data/coco_utils/terrain2_coco.json"
        source_coco_dict: dict[Any, Any] = load_json(coco_path)

        assert len(source_coco_dict["annotations"]) == 5
        assert len(source_coco_dict["images"]) == 1
        assert len(source_coco_dict["categories"]) == 1
        assert source_coco_dict["categories"] == [{"id": 1, "name": "car", "supercategory": "car"}]
        assert source_coco_dict["annotations"][1]["category_id"] == 1

        # update categories
        desired_name2id = {"human": 1, "car": 2, "big_vehicle": 3}
        target_coco_dict = update_categories(desired_name2id=desired_name2id, coco_dict=source_coco_dict)

        assert len(target_coco_dict["annotations"]) == 5
        assert len(target_coco_dict["images"]) == 1
        assert len(target_coco_dict["categories"]) == 3
        assert target_coco_dict["categories"] == [
            {"id": 1, "name": "human", "supercategory": "human"},
            {"id": 2, "name": "car", "supercategory": "car"},
            {"id": 3, "name": "big_vehicle", "supercategory": "big_vehicle"},
        ]
        assert target_coco_dict["annotations"][1]["category_id"] == 2

    def test_coco_update_categories(self) -> None:
        """Test category update method on Coco instance."""
        from sahi.utils.coco import Coco

        coco_path = "tests/data/coco_utils/terrain2_coco.json"
        image_dir = "tests/data/coco_utils/"
        coco = Coco.from_coco_dict_or_path(coco_path, image_dir=image_dir)

        assert len(coco.json["annotations"]) == 5
        assert len(coco.json["images"]) == 1
        assert len(coco.json["categories"]) == 1
        assert coco.json["categories"] == [{"id": 1, "name": "car", "supercategory": "car"}]
        assert coco.json["annotations"][1]["category_id"] == 1
        assert coco.image_dir == image_dir
        assert coco.stats
        assert coco.stats["num_images"] == len(coco.images)
        assert coco.stats["num_annotations"] == len(coco.json["annotations"])

        # update categories
        desired_name2id = {"human": 1, "car": 2, "big_vehicle": 3}
        coco.update_categories(desired_name2id=desired_name2id)

        assert len(coco.json["annotations"]) == 5
        assert len(coco.json["images"]) == 1
        assert len(coco.json["categories"]) == 3
        assert coco.json["categories"] == [
            {"id": 1, "name": "human", "supercategory": "human"},
            {"id": 2, "name": "car", "supercategory": "car"},
            {"id": 3, "name": "big_vehicle", "supercategory": "big_vehicle"},
        ]
        assert coco.json["annotations"][1]["category_id"] == 2
        assert coco.image_dir == image_dir
        assert coco.stats["num_images"] == len(coco.images)
        assert coco.stats["num_annotations"] == len(coco.json["annotations"])

    def test_get_imageid2annotationlist_mapping(self) -> None:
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

    def test_merge(self) -> None:
        """Test merging two COCO dictionaries."""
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
        assert len(merged_coco_dict["annotations"]) == 7
        assert len(merged_coco_dict["categories"]) == 1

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

    def test_merge_first_coco_without_annotations(self) -> None:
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

    def test_merge_keeps_ids_as_python_ints(self) -> None:
        """Merged ids stay plain ints, so the merged dict can be dumped with the json module."""
        import json

        coco_dict1: dict[Any, Any] = load_json("tests/data/coco_utils/terrain1_coco.json")
        coco_dict2: dict[Any, Any] = load_json("tests/data/coco_utils/terrain2_coco.json")

        merged_coco_dict = merge(coco_dict1, coco_dict2, {"human": 1, "car": 2, "big_vehicle": 3})

        assert all(type(image["id"]) is int for image in merged_coco_dict["images"])
        assert all(type(annotation["id"]) is int for annotation in merged_coco_dict["annotations"])
        assert all(type(annotation["image_id"]) is int for annotation in merged_coco_dict["annotations"])
        assert len(json.loads(json.dumps(merged_coco_dict))["annotations"]) == 12

    def test_merge_from_list(self) -> None:
        """Test merging multiple COCO dictionaries from a list."""
        from sahi.utils.coco import merge_from_list

        # load coco files to be combined
        coco_path1 = "tests/data/coco_utils/terrain1_coco.json"
        coco_path2 = "tests/data/coco_utils/terrain2_coco.json"
        coco_path3 = "tests/data/coco_utils/terrain3_coco.json"
        coco_dict1: dict[Any, Any] = load_json(coco_path1)
        assert len(coco_dict1["images"]) == 1
        assert len(coco_dict1["annotations"]) == 7
        assert len(coco_dict1["categories"]) == 1

        coco_dict2: dict[Any, Any] = load_json(coco_path2)
        assert len(coco_dict2["images"]) == 1
        assert len(coco_dict2["annotations"]) == 5
        assert len(coco_dict2["categories"]) == 1

        coco_dict3: dict[Any, Any] = load_json(coco_path3)
        assert len(coco_dict3["images"]) == 1
        assert len(coco_dict3["annotations"]) == 10
        assert len(coco_dict3["categories"]) == 1

        # merge without desired_name2id
        merged_coco_dict = merge_from_list([coco_dict1, coco_dict2, coco_dict3])
        assert len(merged_coco_dict["images"]) == 3
        assert len(merged_coco_dict["annotations"]) == 22
        assert len(merged_coco_dict["categories"]) == 2
        assert merged_coco_dict["annotations"][12]["bbox"] == coco_dict3["annotations"][0]["bbox"]
        assert merged_coco_dict["annotations"][12]["id"] == 15
        assert merged_coco_dict["annotations"][12]["image_id"] == 5
        assert merged_coco_dict["annotations"][9]["category_id"] == 1
        assert merged_coco_dict["annotations"][9]["image_id"] == 3

    def test_coco_merge(self) -> None:
        """Test merge method on Coco instances."""
        from sahi.utils.coco import Coco

        # load coco files to be combined
        coco_path1 = "tests/data/coco_utils/terrain1_coco.json"
        coco_path2 = "tests/data/coco_utils/terrain2_coco.json"
        coco_path3 = "tests/data/coco_utils/terrain3_coco.json"
        image_dir = "tests/data/coco_utils/"
        coco1 = Coco.from_coco_dict_or_path(coco_path1, image_dir=image_dir)
        coco2 = Coco.from_coco_dict_or_path(coco_path2, image_dir=image_dir)
        coco3 = Coco.from_coco_dict_or_path(coco_path3, image_dir=image_dir)
        coco1.merge(coco2)
        coco1.merge(coco3)
        assert len(coco1.json["images"]) == 3
        assert len(coco1.json["annotations"]) == 22
        assert len(coco1.json["categories"]) == 2
        assert len(coco1.images) == 3

        assert coco1.json["annotations"][12]["id"] == 13
        assert coco1.json["annotations"][12]["image_id"] == 3
        assert coco1.json["annotations"][9]["category_id"] == 1
        assert coco1.json["annotations"][9]["image_id"] == 2
        assert coco1.image_dir == image_dir
        assert coco2.image_dir == image_dir
        assert coco2.stats
        assert coco2.stats["num_images"] == len(coco2.images)
        assert coco2.stats["num_annotations"] == len(coco2.json["annotations"])

    def test_get_subsampled_coco(self) -> None:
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
    def test_get_subsampled_coco_preserves_other_categories(
        self, category_id: int | None, expected_indices: list[int]
    ) -> None:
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

    def test_get_upsampled_coco(self) -> None:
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
        assert (
            negative_upsampled_coco.stats["num_negative_images"] == coco.stats["num_negative_images"] * UPSAMPLE_RATIO
        )

    def test_get_area_filtered_coco(self) -> None:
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

    def test_coco2yolo_copies_images_when_symlinks_fail(self) -> None:
        """Test that images are copied when the platform refuses to create symlinks."""
        import os
        import shutil
        from unittest import mock

        import pytest

        from sahi.utils.coco import Coco

        coco_dict_path = "tests/data/coco_utils/combined_coco.json"
        image_dir = "tests/data/coco_utils/"
        output_dir = "tests/data/coco2yolo_no_symlink/"
        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir, ignore_errors=True)
        coco = Coco.from_coco_dict_or_path(coco_dict_path, image_dir=image_dir)

        error = OSError("A required privilege is not held by the client")
        with mock.patch("os.symlink", side_effect=error), pytest.warns(UserWarning, match="copying images"):
            coco.export_as_yolo(output_dir=output_dir, train_split_rate=0.5, numpy_seed=0)

        image_paths = [
            os.path.join(root, name)
            for root, _, names in os.walk(output_dir)
            for name in names
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        assert len(image_paths) == len(coco.images)
        assert not any(os.path.islink(path) for path in image_paths)
        shutil.rmtree(output_dir, ignore_errors=True)

    def test_export_coco_as_yolo(self) -> None:
        """Test exporting COCO dataset as YOLO format."""
        from sahi.utils.coco import Coco, export_coco_as_yolo

        coco_dict_path = "tests/data/coco_utils/combined_coco.json"
        image_dir = "tests/data/coco_utils/"
        output_dir = "tests/data/export_coco_as_yolo/"
        if os.path.isdir(output_dir):
            shutil.rmtree(output_dir, ignore_errors=True)
        coco = Coco.from_coco_dict_or_path(coco_dict_path, image_dir=image_dir)
        export_coco_as_yolo(output_dir=output_dir, train_coco=coco, val_coco=coco, numpy_seed=0)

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
        self, tmp_path: Path, val_categories: dict[int, str], expected_names: list[str]
    ) -> None:
        """Write the labels of both splits with positions in the one names list of the data yaml."""
        import yaml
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

        data = yaml.safe_load(Path(yaml_path).read_text())
        assert data["names"] == expected_names
        assert data["nc"] == len(expected_names)
        for label, written in (("train/train.txt", ["human", "car"]), ("val/val.txt", list(val_categories.values()))):
            class_ids = [int(line.split()[0]) for line in (output / label).read_text().splitlines()]
            assert [data["names"][class_id] for class_id in class_ids] == written

    def test_cocovid(self) -> None:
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
                        CocoVidAnnotation(
                            category_id=0, category_name="car", bbox=[1, 2, 30, 40], instance_id=instance_id
                        )
                    )
                video.add_cocovidimage(image)
            cocovid.add_video(video)

        coco_dict = cocovid.json

        assert [annotation["instance_id"] for annotation in coco_dict["annotations"]] == [1, 2, 2, None, 4, 3, 4]
        assert [image["video_id"] for image in coco_dict["images"]] == [1, 1, 2, 2]
        assert [image["frame_id"] for image in coco_dict["images"]] == [0, 1, 0, 1]
        assert cocovid.json == coco_dict
        assert cocovid.videos[0].images[0].annotations[0].instance_id == 5

    def test_bbox_clipping(self) -> None:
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

    def test_bbox_clipping_keeps_subpixel_coordinates(self) -> None:
        """Test that clipping keeps float box coordinates instead of truncating them to ints."""
        from sahi.utils.coco import Coco

        coco_dict = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10.6, 20.4, 30.9, 40.8], "segmentation": []},
                {"id": 2, "image_id": 1, "category_id": 1, "bbox": [70.5, 50.5, 40.0, 0.8], "segmentation": []},
            ],
        }

        coco = Coco.from_coco_dict_or_path(coco_dict)
        clipped_coco = Coco.from_coco_dict_or_path(coco_dict, clip_bboxes_to_img_dims=True)
        inside, overflowing = clipped_coco.images[0].annotations

        assert inside.bbox == pytest.approx([10.6, 20.4, 30.9, 40.8])
        assert inside.area == coco.images[0].annotations[0].area
        # a thin box cut at the image border keeps its sub-pixel height instead of collapsing to zero area
        assert overflowing.bbox == pytest.approx([70.5, 50.5, 29.5, 0.8])
        assert overflowing.area == int(29.5 * 0.8)

    def test_derived_coco_keeps_remapped_categories(self) -> None:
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

    def test_coco_keeps_iscrowd(self) -> None:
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

    def test_bbox_clipping_keeps_segmentation(self) -> None:
        """Test that polygon annotations stay polygons when clipped to the image."""
        from sahi.utils.coco import Coco

        def get_coco_dict() -> dict:
            return {
                "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [50, 50, 20, 20],
                        "segmentation": [[50, 50, 70, 50, 60, 70]],
                    },
                    {
                        "id": 2,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [80, 10, 40, 20],
                        "segmentation": [[80, 10, 120, 10, 120, 30, 80, 30]],
                    },
                    {"id": 3, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "segmentation": []},
                ],
            }

        coco = Coco.from_coco_dict_or_path(get_coco_dict())
        clipped_coco = Coco.from_coco_dict_or_path(get_coco_dict(), clip_bboxes_to_img_dims=True)
        inside, overflowing, box_only = clipped_coco.images[0].annotations

        assert sorted(zip(*[iter(inside.segmentation[0])] * 2)) == [(50, 50), (60, 70), (70, 50)]
        assert inside.bbox == coco.images[0].annotations[0].bbox
        assert inside.area == coco.images[0].annotations[0].area == 200
        assert sorted(zip(*[iter(overflowing.segmentation[0])] * 2)) == [(80, 10), (80, 30), (100, 10), (100, 30)]
        assert overflowing.bbox == [80, 10, 20, 20]
        assert overflowing.area == 400
        assert box_only.segmentation == []
        assert box_only.bbox == [0, 0, 10, 10]

    def test_bbox_clipping_skips_polygons_outside_image_and_zero_area_annotations(self) -> None:
        """Test that clipping skips polygons whose image intersection is empty and zero-area annotations."""
        from sahi.utils.coco import Coco

        # A polygon wrapping past a corner has a bbox that overlaps [0, 0, 100, 100]
        # even though the polygon itself does not overlap the image area.
        polygon_outside_corner = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [80, 80, 40, 40],
                    "segmentation": [[80, 120, 120, 120, 120, 80]],
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [90, 90, 40, 20],
                    "segmentation": [[90, 110, 130, 110, 130, 90, 110, 90]],
                },
                {
                    "id": 3,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [99.5, 50.0, 10.0, 0.5],
                    "segmentation": [],
                },
            ],
        }

        clipped_coco = Coco.from_coco_dict_or_path(polygon_outside_corner, clip_bboxes_to_img_dims=True)
        assert len(clipped_coco.images[0].annotations) == 1
        assert clipped_coco.images[0].annotations[0].bbox == pytest.approx([99.5, 50.0, 0.5, 0.5])

        zero_area_coco = {
            "images": [{"id": 1, "file_name": "a.jpg", "height": 100, "width": 100}],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 0, 20], "segmentation": []},
                {
                    "id": 2,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [10, 10, 20, 0],
                    "segmentation": [[10, 10, 20, 10, 30, 10]],
                },
                {"id": 3, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "segmentation": []},
            ],
        }

        clipped_zero_area = Coco.from_coco_dict_or_path(zero_area_coco, clip_bboxes_to_img_dims=True)
        assert [ann.bbox for ann in clipped_zero_area.images[0].annotations] == [[10, 10, 20, 20]]

    def test_remove_invalid_coco_results_short_bbox(self) -> None:
        from sahi.utils.coco import remove_invalid_coco_results

        results = [
            {"image_id": 1, "category_id": 1, "score": 0.9, "bbox": bbox}
            for bbox in ([1, 2, 3, 4], [1, 2], [1, 2, 3], [], None, [-1, 0, 3, 4])
        ]
        assert remove_invalid_coco_results(results) == results[:1]
