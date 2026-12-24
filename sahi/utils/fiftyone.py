"""FiftyOne dataset and visualization utilities."""

import subprocess
import sys
from typing import Any

from sahi.utils.import_utils import is_available

if is_available("fiftyone"):
    # to fix https://github.com/voxel51/fiftyone/issues/845
    if sys.platform == "win32":
        _ = subprocess.run("tskill mongod", stderr=subprocess.DEVNULL)
    else:
        _ = subprocess.run(["pkill", "mongod"], stderr=subprocess.DEVNULL)

    # import fo utilities
    import fiftyone as fo
    from fiftyone.utils.coco import COCODetectionDatasetImporter

    def create_fiftyone_dataset_from_coco_file(coco_image_dir: str, coco_json_path: str) -> Any:
        """Create a FiftyOne dataset from COCO format files."""
        coco_importer = COCODetectionDatasetImporter(
            data_path=coco_image_dir, labels_path=coco_json_path, include_id=True
        )
        dataset = fo.Dataset.from_importer(coco_importer, label_field="gt")
        return dataset

    def launch_fiftyone_app(coco_image_dir: str, coco_json_path: str) -> Any:
        """Launch FiftyOne app with COCO dataset."""
        dataset = create_fiftyone_dataset_from_coco_file(coco_image_dir, coco_json_path)
        session = fo.launch_app()
        session.dataset = dataset
        return session
