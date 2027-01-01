---
tags:
  - cli
  - inference
  - coco
  - slicing
  - evaluation
  - fiftyone
---

# CLI Commands

SAHI provides a comprehensive command-line interface for object detection tasks.
This guide covers all available commands with detailed examples and options.

## `predict` command usage

Perform object detection inference on images or videos using sliced inference
for better small object detection.

### Basic Usage

```bash
sahi predict --source image/file/or/folder --model_path path/to/model --model_config_path path/to/config
```

This will perform sliced inference with default parameters and export prediction
visuals to `runs/predict/exp` folder.

### Video Input Support

SAHI supports video inference with the same command structure:

```bash
sahi predict --model_path yolo26s.pt --model_type ultralytics --source video.mp4
```

#### Real-time Video Visualization

View video rendering during inference with the `--view_video` flag:

```bash
sahi predict --model_path yolo26s.pt --model_type ultralytics --source video.mp4 --view_video
```

**Keyboard Controls:**

- **`D`** - Forward 100 frames
- **`A`** - Rewind 100 frames
- **`G`** - Forward 20 frames
- **`F`** - Rewind 20 frames
- **`Esc`** - Exit viewer

> **Tip:** If `--view_video` is slow, add `--frame_skip_interval=20` to skip
> intervals of 20 frames.

### Advanced Slicing Parameters

Customize the slicing behavior for optimal detection:

```bash
sahi predict --slice_width 512 --slice_height 512 \
  --overlap_height_ratio 0.1 --overlap_width_ratio 0.1 \
  --model_confidence_threshold 0.25 \
  --source image/file/or/folder \
  --model_path path/to/model \
  --model_config_path path/to/config
```

#### Exclude Classes

Leave out classes you do not need, by name or by id:

```bash
sahi predict --exclude_classes_by_name "[car,truck]" --source image/file/or/folder --model_path path/to/model
sahi predict --exclude_classes_by_id "[0,2]" --source image/file/or/folder --model_path path/to/model
```

#### Model Configuration

**Detection Framework:**

- `--model_type mmdet` - For MMDetection models
- `--model_type ultralytics` - For Ultralytics/YOLOv5/YOLO11/YOLO26 models
- `--model_type huggingface` - For HuggingFace models
- `--model_type torchvision` - For Torchvision models

**Confidence Threshold:**

- `--model_confidence_threshold 0.25` - Set minimum confidence for detections

**Device and Size:**

- `--model_device cuda:0` - Device to run on. SAHI picks one if you leave it out
- `--image_size 640` - Model input size
- `--batch_size 8` - Slices per forward call. Faster on a GPU
- `--standard_pred_image_size 1920` - Model input size for the full image

#### Postprocessing Options

**Postprocess Type:**

- `--postprocess_type GREEDYNMM` - Greedy non-maximum merging (default)
- `--postprocess_type NMM` - Merging that also follows chains of overlapping boxes
- `--postprocess_type LSNMS` - Experimental, needs the `lsnms` package and `--postprocess_match_metric IOU`
- `--postprocess_type NMS` - Standard non-maximum suppression
- `--postprocess_type STITCH` - Keep whole boxes and drop or join the ones cut by a slice border

**Match Metrics:**

- `--postprocess_match_metric IOS` - Intersection over smaller area (default)
- `--postprocess_match_metric IOU` - Intersection over union

**Additional Options:**

- `--postprocess_match_threshold 0.5` - Set matching threshold
- `--postprocess_class_agnostic` - Ignore category IDs during postprocessing
- `--force_postprocess_type` - Keep the chosen type at low confidence. Below 0.1 SAHI switches to NMS with IOU otherwise

#### Export Options

**Visual Exports:**

- `--novisual` - Disable prediction visualization exports
- `--visual_export_format JPG` - Set export format (JPG, PNG, etc.)
- `--visual_bbox_thickness 2` - Thickness of the boxes
- `--visual_text_size 0.5` - Size of the label text
- `--visual_text_thickness 1` - Thickness of the label text
- `--visual_hide_labels` - Hide the labels
- `--visual_hide_conf` - Hide the scores

**Data Exports:**

- `--export_pickle` - Export prediction pickles
- `--export_crop` - Export cropped detections

**Printed Details:**

- `--verbose 0` - Do not print the number of slices and the prediction times
- `--verbose 2` - Also print how long each step took

#### Inference Modes

By default, SAHI performs multi-stage inference (both standard and sliced
prediction):

- `--no_sliced_prediction` - Disable sliced inference (standard only)
- `--no_standard_prediction` - Disable standard inference (sliced only)
- `--preset balanced` - Use the settings of a [preset](guides/sliced-inference.md#presets): `balanced`, `fast`, `precise` or a YAML file

### COCO Dataset Evaluation

Perform prediction using a COCO annotation file for evaluation:

```bash
sahi predict --dataset_json_path dataset.json \
  --source path/to/coco/image/folder \
  --model_path path/to/model
```

Adding `--dataset_json_path` also exports predictions as a COCO JSON file to `runs/predict/exp/result.json`. You can then use:

- `sahi coco evaluate` - Calculate COCO evaluation metrics
- `sahi coco analyse` - Generate detailed error analysis plots

### Progress Reporting

Enable a progress bar to track inference progress:

```bash
sahi predict --model_path path/to/model --source images/ \
  --slice_width 512 --slice_height 512 --progress_bar
```

> **Note:** The `--progress_bar` flag controls CLI visual progress. The
> `progress_callback` parameter is available in the Python API but not exposed
> as a CLI option.

---

## `predict-fiftyone` command usage

Perform sliced inference and visualize results interactively using the FiftyOne
App.

### Basic Usage

```bash
sahi predict-fiftyone --image_dir image/file/or/folder \
  --dataset_json_path dataset.json \
  --model_path path/to/model \
  --model_config_path path/to/config
```

This will perform sliced inference with default parameters and launch the
FiftyOne App for interactive exploration.

### Additional Parameters

All parameters from the [`sahi predict`](#predict-command-usage) command are
supported.

---

## `coco fiftyone` command usage

Visualize and compare multiple detection results on your COCO dataset using
FiftyOne UI.

### Basic Usage

You need to convert your predictions to
[COCO result JSON format](https://cocodataset.org/#format-results). Use
[`sahi predict`](#predict-command-usage) to generate this format.

```bash
sahi coco fiftyone --image_dir dir/to/images \
  --dataset_json_path dataset.json \
  cocoresult1.json cocoresult2.json
```

This opens a FiftyOne app that visualizes the dataset and compares 2 detection
results ordered by misdetections.

### Options

- `--iou_thresh 0.5` - Set IOU threshold for FP/TP classification

---

## `coco slice` command usage

Slice large images and their COCO format annotations into smaller tiles.

### Basic Usage

```bash
sahi coco slice --image_dir dir/to/images \
  --dataset_json_path dataset.json
```

Slices images and COCO annotations, exporting them to the output folder.

### Parameters

**Slice Dimensions:**

- `--slice_size 512` - Set slice height and width (default: 512)

**Overlap:**

- `--overlap_ratio 0.2` - Set overlap ratio for height/width (default: 0.2)

**Filtering:**

- `--ignore_negative_samples` - Exclude images without annotations
- `--min_area_ratio 0.1` - Leave out annotations that keep less than this share of their area in a slice (default: 0.1)

**Output:**

- `--output_dir output/folder` - Specify output directory

---

## `coco yolo` command usage

Convert COCO format datasets to YOLO format for training with Ultralytics.

> **Windows Users:** Open Anaconda prompt or Windows CMD **as administrator** to
> create symlinks properly.

### Basic Usage

```bash
sahi coco yolo --image_dir dir/to/images \
  --dataset_json_path dataset.json \
  --train_split 0.9
```

Converts the COCO dataset to YOLO format and exports to `runs/coco2yolo/exp`
folder.

### Parameters

- `--train_split 0.9` - Set training split ratio (default: 0.9)
- `--project output/folder` - Specify output directory
- `--name exp` - Specify the name of the run folder (default: `exp`)
- `--seed 1` - Set the random seed of the split (default: 1)
- `--disable_symlink` - Copy the images instead of linking them, needed on Google Colab

---

## `coco evaluate` command usage

Calculate COCO evaluation metrics (mAP, mAR) for your predictions.

### Basic Usage

You need to convert your predictions to
[COCO result JSON format](https://cocodataset.org/#format-results). Use
[`sahi predict`](#predict-command-usage) to generate this format.

```bash
sahi coco evaluate --dataset_json_path dataset.json \
  --result_json_path result.json
```

Calculates COCO evaluation metrics and exports results to the output folder.

### Parameters

**Metric Type:**

- `--type bbox` - Evaluate bounding box detections (default)
- `--type segm` - Evaluate instance segmentation masks

**Scoring Options:**

- `--classwise` - Calculate per-class scores in addition to overall metrics

**Detection Limits:**

- `--max_detections 100` - Set max detections per image (default: `500`)

**IOU Thresholds:**

- `--iou_thrs 0.5` - Specify IOU threshold (default: 0.50:0.95 and 0.5)

**Output:**

- `--out_dir output/folder` - Specify output directory

**Backend:**

- `--backend ultrafast` - Use [ultrafast-pycocotools](https://github.com/developer0hye/ultrafast-pycocotools) instead of pycocotools (install with `pip install "sahi[ultrafast]"`)

---

## `coco analyse` command usage

Generate detailed error analysis plots for COCO predictions. The plots need
matplotlib and pycocotools: `pip install "sahi[plot]" pycocotools`.

### Basic Usage

You need to convert your predictions to
[COCO result JSON format](https://cocodataset.org/#format-results). Use
[`sahi predict`](#predict-command-usage) to generate this format.

```bash
sahi coco analyse --dataset_json_path dataset.json \
  --result_json_path result.json \
  --out_dir output/directory
```

Generates comprehensive error analysis plots and exports them to the specified
folder.

### Parameters

**Analysis Type:**

- `--type bbox` - Analyze bounding box detections (default)
- `--type segm` - Analyze instance segmentation masks

**Additional Plots:**

- `--no_extraplots` - Do not generate the extra mAP bar plots and annotation area statistics

**Area Regions:**

- `--areas "[1024, 9216, 10000000000]"` - Define area regions for analysis
  (default: small/medium/large COCO areas)

---

## `env` command usage

Display installed package versions related to SAHI.

### Usage

```bash
sahi env
```

### Example Output

```text
torch version 2.13.0 is available.
torchvision version 0.28.0 is available.
ultralytics version 8.4.245 is available.
transformers version 5.27.1 is available.
fiftyone version 1.22.1 is available.
pillow version 13.0.0 is available.
opencv-python version 5.1.0.95 is available.
```

---

## `version` command usage

Display your currently installed SAHI version.

### Usage

```bash
sahi version
```

---

## Custom Scripts

All scripts can be downloaded from the
[scripts directory](https://github.com/obss/sahi/tree/main/scripts) and modified
for your specific needs.

After installing SAHI via pip, all scripts can be called from any directory:

```bash
python script_name.py
```

---

## Additional Resources

- [Prediction Utilities](predict.md): Python API for prediction parameters and
  visualization
- [COCO Utilities](coco.md): Python API for COCO dataset operations
- [Model Integrations](guides/models.md): Framework-specific setup guides
- [Interactive Notebooks](notebooks.md): Hands-on examples for all frameworks
