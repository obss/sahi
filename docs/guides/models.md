---
tags:
  - models
  - inference
  - ultralytics
  - mmdetection
  - huggingface
  - torchvision
  - detectron2
  - yolov5
  - roboflow
---

# Model Integrations

SAHI works with any object detection framework through a unified API. Load your
model once with `AutoDetectionModel.from_pretrained()`, then use it with any SAHI
function: sliced prediction, batch inference, CLI, etc.

## Ultralytics (YOLO)

Supports [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26),
[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11),
[Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8), and all
Ultralytics model variants including segmentation and oriented bounding box models.

```bash
pip install ultralytics
```

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo26n.pt",
    confidence_threshold=0.25,
    device="cuda:0",  # or "cpu"
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2,
)
```

Ultralytics models also support **native GPU batch inference** for faster
processing of multiple slices:

```python
result = get_sliced_prediction(
    "large_image.jpg",
    detection_model,
    slice_height=640,
    slice_width=640,
    batch_size=8,  # process 8 slices at once
)
```

On a CPU, `cpu_workers` runs several slices of an ONNX model at the same time, each on one
core. More workers need more memory, so pass a smaller number for large models. Export the
weights with `dynamic=True` or the default batch of 1:

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo26n.onnx",
    confidence_threshold=0.25,
    device="cpu",
    cpu_workers=0,  # 0 uses every core
)
```

On an NVIDIA GPU, FP16 and a compiled network can make sliced inference about
2 to 3 times faster than the FP32 default on large images. Set `image_size` to the
slice size and `batch_size` above 1 so slices are cut from the image on the GPU. For
detection models, `compile` only has an effect on this path:

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo26n.pt",
    confidence_threshold=0.25,
    device="cuda:0",
    image_size=640,
    half=True,  # FP16 with channels last layout
    compile=True,  # torch.compile on the first call, which takes longer
)

result = get_sliced_prediction(
    "large_image.jpg",
    detection_model,
    slice_height=640,
    slice_width=640,
    perform_standard_pred=False,
    batch_size=8,
)
```

A TensorRT engine exported with `yolo export format=engine half=True dynamic=True batch=16`
also works as `model_path`, with `batch_size` up to its export batch.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb)

---

## YOLOE

YOLOE models with prompt-free and open-vocabulary detection.

```bash
pip install ultralytics
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="yoloe",
    model_path="yoloe-26l-seg-pf.pt",
    confidence_threshold=0.25,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics_yoloe.ipynb)

---

## SAM 3

Segments every object that matches a text prompt. The names in `category_mapping`
are the prompts. Download `sam3.pt` from
[Hugging Face](https://huggingface.co/facebook/sam3) after accepting its license.

```bash
pip install -U ultralytics
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="sam3",
    model_path="sam3.pt",
    category_mapping={"0": "car", "1": "person"},
    confidence_threshold=0.4,
    device="cuda:0",
    half=True,
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

Slices are predicted one at a time, so slicing finds more small objects but is
much slower than one full image prediction. The default `image_size` is 1008. With
`image_size=672` slices run about 3 times faster and a few small objects can be missed.

### Masks for the boxes of another detector

SAM and SAM 2 have no text prompts. Find the boxes with SAHI and pass them to SAM:

```python
from ultralytics import SAM

result = get_sliced_prediction("image.jpg", detection_model, slice_height=512, slice_width=512)
boxes = [prediction.bbox.to_xyxy() for prediction in result.object_prediction_list]
masks = SAM("sam2.1_b.pt")("image.jpg", bboxes=boxes)[0].masks
```

---

## YOLO-World (Zero-Shot)

Open-vocabulary detection: detect objects by text description without
retraining.

```bash
pip install ultralytics
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="yolo-world",
    model_path="yolov8s-worldv2.pt",
    confidence_threshold=0.1,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

---

## YOLOv5

Classic YOLOv5 models via the `yolov5` pip package.

```bash
pip install yolov5
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="yolov5",
    model_path="yolov5s.pt",
    confidence_threshold=0.25,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_yolov5.ipynb)

---

## HuggingFace Transformers

Use object detection and zero-shot object detection models from the HuggingFace
Hub (DETR, Deformable DETR, DETA, RT-DETR, D-FINE, RF-DETR, GroundingDINO, etc.).

```bash
pip install transformers timm
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="huggingface",
    model_path="facebook/detr-resnet-50",
    confidence_threshold=0.3,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

GroundingDINO models require text-conditioned inference. Use `text_labels` when
the target categories are known, so SAHI can assign stable category ids to those
labels. Additional grounded phrases returned by the processor are appended as
new categories.

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="huggingface",
    model_path="IDEA-Research/grounding-dino-tiny",
    confidence_threshold=0.25,
    text_threshold=0.20,
    text_labels=["car", "truck", "person"],
    device="cuda:0",
)
```

### Zero-shot parameters

In addition to the [common parameters](#common-parameters), zero-shot
(GroundingDINO) models accept:

| Parameter | Type | Description |
| ----------- | ------ | ------------- |
| `text_labels` | `list[str]` | Fixed categories to detect, e.g. `["car", "truck"]`. Each gets a stable category id; phrases outside this list are dropped |
| `text_prompt` | str | Free-form prompt (e.g. `"a car. a truck."`) used when `text_labels` is not set; returned phrases become categories dynamically |
| `text_threshold` | float | Minimum score for matching a box to a text token (default: 0.25) |

HuggingFace object detection notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_huggingface.ipynb)

GroundingDINO zero-shot detection notebook:
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_groundingdino.ipynb)

---

## HuggingFace Segmentation

Run segmentation models from the HuggingFace Hub. SAHI returns each segment as
an `ObjectPrediction` with a polygon mask, so sliced inference and
postprocessing work the same as for detection.

| Architecture | `instance` | `semantic` | `panoptic` |
| ------------ | :--------: | :--------: | :--------: |
| MaskFormer   |     ✅     |     ✅     |     ✅     |
| Mask2Former  |     ✅     |     ✅     |     ✅     |
| OneFormer    |     ✅     |     ✅     |     ✅     |

The available heads depend on the checkpoint (e.g.
`facebook/mask2former-swin-tiny-coco-instance` is instance-only). OneFormer
selects the head at inference time, so a single checkpoint serves all three.

```bash
pip install transformers timm
```

```python
from sahi.models.huggingface_segmentation import SegmentationType

detection_model = AutoDetectionModel.from_pretrained(
    model_type="huggingface_segmentation",
    model_path="facebook/mask2former-swin-tiny-coco-instance",
    confidence_threshold=0.5,
    device="cuda:0",
    segmentation_type=SegmentationType.INSTANCE_SEGMENTATION,
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

Switch `segmentation_type` to `SEMANTIC_SEGMENTATION` or
`PANOPTIC_SEGMENTATION` to use the matching head. Note that semantic
segmentation merges every instance of a class into a single mask, so one
`ObjectPrediction` is returned per class rather than per instance.

### Segmentation parameters

In addition to the [common parameters](#common-parameters), this model accepts:

| Parameter | Type | Description |
| ----------- | ------ | ------------- |
| `segmentation_type` | `SegmentationType` | `INSTANCE_SEGMENTATION` (default), `SEMANTIC_SEGMENTATION`, or `PANOPTIC_SEGMENTATION` |
| `min_segment_area` | int | Drop segments smaller than this many pixels (default: 100) |
| `overlap_mask_area_threshold` | float | Merge/discard disconnected parts within a mask (default: 0.8) |
| `label_ids_to_fuse` | `list[int]` | Panoptic only, fuses all instances of these labels into one segment |
| `token` | str | HuggingFace access token for gated/private models (falls back to `$HF_TOKEN`) |

---

## RT-DETR

Real-Time Detection Transformer for high-accuracy real-time detection.

```bash
pip install ultralytics
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="rtdetr",
    model_path="rtdetr-l.pt",
    confidence_threshold=0.3,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_rtdetr.ipynb)

---

## LibreYOLO

MIT-licensed YOLO models with an Ultralytics compatible API.

```bash
pip install libreyolo
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="libreyolo",
    model_path="LibreYOLO9t.pt",
    confidence_threshold=0.3,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

---

## TorchVision

Use built-in TorchVision detection models (Faster R-CNN, RetinaNet, FCOS, SSD,
etc.).

```bash
pip install torch torchvision
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="torchvision",
    model_path="fasterrcnn_resnet50_fpn",
    confidence_threshold=0.3,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_torchvision.ipynb)

---

## MMDetection

Supports the full MMDetection model zoo (300+ models).

```bash
pip install mmdet mmcv mmengine
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="mmdet",
    model_path="path/to/checkpoint.pth",
    config_path="path/to/config.py",
    confidence_threshold=0.25,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_mmdetection.ipynb)

---

## Detectron2

Use Facebook's Detectron2 models for detection and instance segmentation.

```bash
pip install detectron2
```

```python
detection_model = AutoDetectionModel.from_pretrained(
    model_type="detectron2",
    model_path="path/to/model_final.pth",
    config_path="path/to/config.yaml",
    confidence_threshold=0.25,
    device="cuda:0",
)

result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_detectron2.ipynb)

---

## Roboflow (RF-DETR)

Use Roboflow's RF-DETR models for detection and segmentation.

```bash
pip install rfdetr
```

Pass the model with the `model` argument. A plain string is treated as a Roboflow Universe
model id and requires an API key; an RF-DETR class name selects a local model instead.

=== "Roboflow Universe (API key)"

    ```python
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="roboflow",
        model="rfdetr-base",  # Universe model id
        api_key="YOUR_API_KEY",  # or set ROBOFLOW_API_KEY
        confidence_threshold=0.3,
        device="cuda:0",
    )
    ```

=== "Local weights (no API key)"

    ```python
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="roboflow",
        model="RFDETRSegMedium",  # RF-DETR class name, or the class/instance itself
        model_path="checkpoint.pth",  # your locally trained weights
        category_mapping={"0": "cat", "1": "dog"},  # required for custom classes
        image_size=640,  # must match the training resolution
        confidence_threshold=0.3,
        device="cuda:0",
    )
    ```

```python
result = get_sliced_prediction(
    "image.jpg",
    detection_model,
    slice_height=512,
    slice_width=512,
)
```

Available RF-DETR models: `RFDETRBase`, `RFDETRNano`, `RFDETRSmall`, `RFDETRMedium`, `RFDETRLarge`,
`RFDETRSegNano`, `RFDETRSegSmall`, `RFDETRSegMedium`, `RFDETRSegLarge`, `RFDETRSegXLarge`, `RFDETRSeg2XLarge`.

`category_mapping` determines `num_classes`, so a custom model needs it or the head will not match
the checkpoint. Without a `category_mapping` the model keeps rfdetr's default classes, so the
pretrained COCO models need no mapping. With rfdetr 1.7 or newer the predictions also get rfdetr's
class names. `image_size` is only applied when `model_path` is set.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_roboflow.ipynb)

---

## Common Parameters

All models accept these parameters in `AutoDetectionModel.from_pretrained()`:

| Parameter | Type | Description |
| ----------- | ------ | ------------- |
| `model_type` | str | Framework name (see sections above) |
| `model_path` | str | Path to weights file or model name |
| `config_path` | str | Config file path (MMDetection, Detectron2) |
| `confidence_threshold` | float | Minimum score to keep a detection (default: 0.3) |
| `device` | str | `"cpu"`, `"cuda:0"`, `"mps"`, etc. |
| `category_mapping` | dict | Map category IDs to names, keys are strings: `{"0": "car", "1": "person"}` |
| `category_remapping` | dict | Remap category ids after inference, keys are the original ids as strings and values the new ids: `{"0": 3, "1": 4}`. Category names are kept |
| `image_size` | int | Override model input resolution |
| `load_at_init` | bool | Load weights immediately (default: True) |

## Using a Pre-loaded Model

If you already have a model instance, pass it directly instead of a path:

```python
from ultralytics import YOLO

yolo_model = YOLO("yolo26n.pt")
# ... customize the model ...

detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model=yolo_model,
    confidence_threshold=0.25,
    device="cuda:0",
)
```

## Next Steps

- [How Sliced Inference Works](sliced-inference.md): Understand the algorithm
- [Prediction Utilities](../predict.md): Advanced prediction options
- [Interactive Notebooks](../notebooks.md): Hands-on examples for each framework
