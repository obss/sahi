import json
from pathlib import Path
from typing import Any


def write_masks_with_boxes(tmp_path: Path) -> tuple[Path, Path]:
    """Write a small and a medium object, both found, and a false positive with a small mask in a medium box."""

    def square(x: int, y: int, size: int) -> dict[str, Any]:
        polygon = [x, y, x + size, y, x + size, y + size, x, y + size]
        return {"image_id": 1, "category_id": 0, "bbox": [x, y, size, size], "segmentation": [polygon]}

    objects = [square(10, 10, 20), square(60, 10, 50)]
    # 800 px mask in a 1600 px box, the small group ends at 1024 px
    triangle = {**square(10, 100, 40), "segmentation": [[10, 100, 50, 100, 10, 140]]}
    dataset = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 200}],
        "categories": [{"id": 0, "name": "car", "supercategory": "car"}],
        "annotations": [
            {**obj, "id": i, "iscrowd": 0, "area": obj["bbox"][2] ** 2} for i, obj in enumerate(objects, 1)
        ],
    }
    result = [{**triangle, "score": 0.9}, *({**obj, "score": 0.8} for obj in objects)]
    (tmp_path / "dataset.json").write_text(json.dumps(dataset))
    (tmp_path / "result.json").write_text(json.dumps(result))
    return tmp_path / "dataset.json", tmp_path / "result.json"
