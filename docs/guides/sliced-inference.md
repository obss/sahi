---
tags:
  - slicing
  - inference
  - small-object-detection
  - conceptual
---

# How Sliced Inference Works

## The Problem: Small Objects in Large Images

Standard object detectors resize input images to a fixed resolution (e.g.
640x640) before running inference. When your source image is much larger, say a
4K drone photo or a satellite tile, small objects get downscaled to just a few
pixels and become undetectable.

<div align="center">
  <img width="700" alt="sliced inference" src="https://raw.githubusercontent.com/obss/sahi/main/resources/sliced_inference.gif">
</div>

## The Solution: Slice, Detect, Merge

SAHI solves this in three steps:

### 1. Slice the image into overlapping tiles

The input image is divided into a grid of smaller patches. Each patch is sized to
match what the detector expects (e.g. 512x512), so objects within each patch
retain enough pixel detail for reliable detection.

Overlapping regions between tiles ensure that objects sitting on a tile boundary
are fully visible in at least one patch.

```text
+--------+--------+--------+
|        |overlap |        |
|  tile  |<------>|  tile  |
|   1    |        |   2    |
+--------+--------+--------+
|overlap |        |overlap |
|  tile  |  tile  |  tile  |
|   3    |   4    |   5    |
+--------+--------+--------+
```

Key parameters:

| Parameter | What it controls |
| ----------- | ----------------- |
| `slice_height` / `slice_width` | Size of each tile in pixels |
| `overlap_height_ratio` / `overlap_width_ratio` | Fraction of overlap between adjacent tiles (at least 0.0 and less than 1.0) |
| `auto_slice_resolution` | Let SAHI pick tile sizes based on image resolution |

### 2. Run the detector on every tile

Each tile is passed through the object detection model independently. Because the
tiles are small, objects that were tiny in the full image now occupy a meaningful
portion of the input and can be detected reliably.

Optionally, SAHI also runs the detector on the **full image**, resized to the
model's input size, `image_size` (`perform_standard_pred=True`, the default). This catches
large objects that might get split across multiple tiles.

### 3. Merge predictions back to the full image

Tile-level predictions are mapped back to full-image coordinates. Because tiles
overlap, the same object will often be detected in multiple tiles. SAHI applies a
postprocessing step to merge or suppress these duplicates:

- **GreedyNMM** (default): Merges each box with the boxes that overlap it. The merged box
  covers all of them and keeps the highest score. Best for most use cases.
- **NMM**: Non-Maximum Merging. Similar to GreedyNMM, but also follows chains: if A
  overlaps B and B overlaps C, all three become one box.
- **NMS**: Non-Maximum Suppression. Keeps the highest-scoring box and discards
  overlapping ones. Use when you want strict, non-merged detections.
  Models with rotated boxes (OBB) always use it and compare the rotated boxes, so ships
  side by side at an angle stay separate. If pieces of objects cut by a slice border are
  left over, try `postprocess_match_threshold=0.3`.
- **LSNMS**: Locality-Sensitive NMS. Experimental, needs the `lsnms` package and
  only works with IOU.
- **STITCH**: Keeps the boxes that a slice saw whole and drops the ones cut by a slice
  border. Pieces of an object that no slice saw whole are joined. More accurate than
  GreedyNMM in our tests on COCO and VisDrone, and faster with masks. Whole boxes are
  not joined, so overlapping parked cars stay separate, but a car half hidden by a tree
  can get a shorter box. It does not use the overlap metric below.

The merge step can use different overlap metrics:

- **IOS** (Intersection over Smaller): More aggressive merging; good when object
  sizes vary widely.
- **IOU** (Intersection over Union): Standard metric; more conservative.

## When to Use Sliced Inference

Sliced inference helps most when:

- Your images are significantly larger than the model's input resolution
- You need to detect **small objects** (vehicles in satellite images, people in
  wide-angle surveillance, defects in high-res inspection photos)
- Standard detection misses objects or produces low confidence scores

It may not be necessary when:

- Your images are already close to the model's input size
- You only care about large, prominent objects
- Inference speed is more important than recall

## Tuning Tips

**Tile size**: Match the detector's training resolution. For YOLO models trained
at 640x640, slices of 512--640 work well.

**Overlap ratio**: Start with 0.2 (20%). Increase to 0.3--0.4 if you notice
missed detections at tile boundaries. Higher overlap means more tiles and slower
inference.

**Batch size**: On a GPU, pass `batch_size=8` or higher to `get_sliced_prediction` so slices run in one forward call. On a 1740x3204 image cut into 91 slices of 320 with YOLO11n on an RTX 4000 Ada laptop GPU, `batch_size=1` took 280 ms and `batch_size=16` took 95 ms.

**Standard prediction**: Keep `perform_standard_pred=True` unless you are certain
all objects of interest are small. The full-image pass catches large objects that
would be split across tiles. Set `standard_pred_image_size`, for example to 1920, to
run it at a larger size than the tiles. This can find more small objects, but it is
slower and needs more memory on very large images. Exports without `dynamic=True` keep
the size they were exported with.

**Postprocessing threshold**: The `postprocess_match_threshold` controls how
aggressively duplicates are merged. Lower values merge more; higher values keep
more separate boxes. Default of 0.5 works for most cases.

**Threads**: Give each thread its own `detection_model`, because a model keeps its last predictions. If merging many boxes takes most of the time, several threads in normal Python can be slower than one, so use separate processes instead.

**Python without the GIL** (experimental): SAHI also runs on free-threaded Python 3.14, where threads can merge boxes at the same time. OpenCV has no ready package for it yet, so you have to build OpenCV yourself and start Python with `PYTHON_GIL=0`.

## Presets

A preset is a ready-made set of settings for one goal, a starting point without tuning each setting yourself:

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

detection_model = AutoDetectionModel.from_pretrained("ultralytics", "yolo26n.pt", preset="balanced")
result = get_sliced_prediction("image.jpg", detection_model)

# your own values win, the rest still comes from the preset
result = get_sliced_prediction("image.jpg", detection_model, batch_size=4)
```

| Preset | What it does | Best for | Speed\* |
| --- | --- | --- | --- |
| `None` (default) | Slice size picked per image, one slice at a time, plus the full image, in FP32 | Existing code, nothing changes | 1x |
| `balanced` | Slices of 640 in batches of 8, plus the full image resized to 640 | General use. Finds as many large objects as the defaults | 1.7x to 3.4x |
| `fast` | Slices of 640 in batches of 8, without the full image | Video and edge devices, when large objects matter less | 2x to 7x |
| `precise` | Only the full image resized to 1920. Images larger than 1920 also get slices of 1920 in batches of 8 | Small objects in drone, satellite or inspection images, with few false detections | 1.9x to 4.5x |

All presets run Ultralytics models in FP16 on an NVIDIA GPU. The `sahi predict` command takes the same presets with `--preset`, and the options you type win. Presets are tuned for the models SAHI runs through Ultralytics, such as YOLO and RT-DETR. Other models only take the slice and batch settings.

\* Compared with `get_sliced_prediction` without a preset, which runs the slices one at a time. Measured on drone images with YOLO26 models on NVIDIA GPUs. The gain depends on the GPU and the model.

The presets assume a model trained at 640x640. Pass `image_size` as well if yours was trained at another size. RT-DETR
models and exports without `dynamic=True` can miss many objects with `precise`. `precise` scales the image up to 1920, which helps
with small objects but makes large objects harder to find, so use it when the objects you care about are small.

To use your own settings, put them in a YAML file and pass its path, `preset="my_preset.yaml"` or `--preset my_preset.yaml`. Every line is optional.
For example, this file slices at 640 and also runs the full image at 1920:

```yaml
image_size: 640                # model input size for each slice
half: true                     # FP16, only used by Ultralytics models
slice_height: 640
slice_width: 640
batch_size: 8                  # slices per forward call
perform_standard_pred: true    # also run the full image
standard_pred_image_size: 1920 # model input size for the full image
```

## Next Steps

- [Quick Start](../quick-start.md): Get up and running with SAHI
- [Model Integrations](models.md): Use SAHI with your detection framework
- [Postprocessing Backends](../postprocess/backends.md): Configure NMS/NMM
  backend for speed
