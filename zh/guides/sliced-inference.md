---
tags:
  - slicing
  - inference
  - small-object-detection
  - conceptual
---

# 切片推理工作原理

## 问题：大图像中的小目标

标准目标检测器会在推理前将输入图像缩放到固定分辨率，例如 640x640。当源图像的尺寸大得多时，例如 4K 无人机照片或卫星图像块，小目标会被缩小到只有几个像素，从而难以检测。

<div align="center">
  <img width="700" alt="sliced inference" src="https://raw.githubusercontent.com/obss/sahi/main/resources/sliced_inference.gif">
</div>

## 解决方案：切片、检测、合并

SAHI 通过三个步骤解决这一问题：

### 1. 将图像切分为相互重叠的图块

输入图像会被划分为由较小图块组成的网格。每个图块的尺寸与检测器预期的输入尺寸匹配，例如 512x512，因此图块中的目标会保留足够的像素细节，以便可靠检测。

相邻图块之间的重叠区域可以确保位于图块边界上的目标，至少会在一个图块中完整显示。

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

关键参数：

| 参数 | 控制内容 |
| ------ | ---------- |
| `slice_height` / `slice_width` | 每个图块的像素尺寸 |
| `overlap_height_ratio` / `overlap_width_ratio` | 相邻图块之间的重叠比例（不小于 0.0 且小于 1.0） |
| `auto_slice_resolution` | 由 SAHI 根据图像分辨率选择图块尺寸 |

### 2. 在每个图块上运行检测器

每个图块都会独立传入目标检测模型。由于图块尺寸较小，原本在完整图像中很小的目标会占据更大比例，因此能够可靠检测。

SAHI 还可以选择在缩放到模型输入尺寸（`image_size`）的**完整图像**上运行检测器（`perform_standard_pred=True`，默认启用）。这样可以检测可能被多个图块切开的大型目标。

### 3. 将预测结果映射并合并回完整图像

图块级预测结果会映射回完整图像的坐标系。由于图块之间存在重叠，同一个目标通常会在多个图块中被检测到。SAHI 会执行后处理步骤，合并或抑制这些重复结果：

- **GreedyNMM**（默认）：将每个边界框与和它重叠的边界框合并。合并后的边界框覆盖所有这些框，并保留最高分数。适用于大多数场景。
- **NMM**：非最大合并。与 GreedyNMM 类似，但会沿重叠关系继续合并：如果 A 与 B 重叠、B 与 C 重叠，三者会合并为一个框。
- **NMS**：非最大抑制。保留分数最高的边界框并丢弃重叠框。适用于需要严格保留独立检测结果的场景。带旋转框（OBB）的模型始终使用它，并比较旋转框本身，因此斜着并排停靠的船只会保持独立。如果留下了被切片边缘截断的目标碎片，可以尝试 `postprocess_match_threshold=0.3`。
- **LSNMS**：局部敏感非最大抑制（Locality-Sensitive NMS）。实验性功能，需要安装 `lsnms` 包，且仅支持 IOU。
- **STITCH**：保留切片中完整可见的边界框，丢弃被切片边缘截断的边界框。如果没有任何切片完整看到某个目标，则将它的各部分拼接起来。在我们的 COCO 和 VisDrone 测试中比 GreedyNMM 更准确，处理掩码时也更快。完整的边界框不会被合并：相互重叠的停放车辆会保持独立，但被树遮住一半的车辆，其边界框可能偏短。它不使用下面的重叠指标。

合并步骤可以使用不同的重叠指标：

- **IOS**（Intersection over Smaller）：交集与较小面积之比。合并更积极，适用于目标尺寸差异较大的场景。
- **IOU**（Intersection over Union）：交并比。标准指标，合并相对保守。

## 何时使用切片推理

切片推理在以下场景中最有帮助：

- 图像尺寸显著大于模型输入分辨率
- 需要检测**小目标**，例如卫星图像中的车辆、广角监控画面中的人员、高分辨率检查照片中的缺陷
- 标准检测遗漏目标或置信度较低

以下场景可能不需要切片推理：

- 图像尺寸已经接近模型输入尺寸
- 只关心较大、较明显的目标
- 推理速度比召回率更重要

## 调优建议

**图块尺寸**：与检测器的训练分辨率匹配。对于使用 640x640 图像训练的 YOLO 模型，512--640 的切片尺寸通常效果较好。

**重叠比例**：建议从 0.2（20%）开始。如果图块边界附近出现漏检，可以提高到 0.3--0.4。重叠比例越高，图块越多，推理速度也越慢。

**批大小**：在 GPU 上，建议为 `get_sliced_prediction` 传入 `batch_size=8` 或更大的值，让多个切片在一次前向推理中一起处理。在 RTX 4000 Ada 笔记本 GPU 上使用 YOLO11n，将 1740x3204 的图像切成 91 个 320 切片时，`batch_size=1` 耗时 280 毫秒，`batch_size=16` 耗时 95 毫秒。

**标准预测**：除非可以确定所有目标都很小，否则建议保持 `perform_standard_pred=True`。完整图像推理可以检测可能被图块切开的大型目标。设置 `standard_pred_image_size`（例如 1920）可以让这一步以比图块更大的尺寸运行。这样可以找到更多小目标，但速度更慢，在非常大的图像上需要更多内存。未使用 `dynamic=True` 导出的模型仍以导出时的尺寸运行。

**后处理阈值**：`postprocess_match_threshold` 控制合并重复结果的积极程度。值越小，合并越多；值越大，保留的独立边界框越多。默认值 0.5 适用于大多数场景。

**线程**：模型会保存最近一次的预测结果，因此请为每个线程创建各自的 `detection_model`。如果大部分时间用于合并大量边界框，在普通 Python 中使用多个线程可能比单线程更慢，此时请改用多个进程。

**无 GIL 的 Python**（实验性）：SAHI 也可以在 free-threaded Python 3.14 上运行，多个线程可以同时合并边界框。OpenCV 目前还没有对应的预编译包，需要自行编译 OpenCV，并使用 `PYTHON_GIL=0` 启动 Python。

## 预设 { #presets }

预设是针对一个目标准备好的一组参数，无需逐一调参即可作为起点：

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

detection_model = AutoDetectionModel.from_pretrained("ultralytics", "yolo26n.pt", preset="balanced")
result = get_sliced_prediction("image.jpg", detection_model)

# 自己传入的值优先，其余仍来自预设
result = get_sliced_prediction("image.jpg", detection_model, batch_size=4)
```

| 预设 | 具体设置 | 适用场景 | 速度\* |
| --- | --- | --- | --- |
| `None`（默认） | 按图像选择切片大小，逐个处理切片，并加上完整图像，使用 FP32 | 现有代码，没有任何变化 | 1 倍 |
| `balanced` | 640 切片，每批 8 个，外加缩放到 640 的完整图像 | 通用。检出的大型目标与默认设置一样多 | 1.7 至 3.4 倍 |
| `fast` | 640 切片，每批 8 个，不处理完整图像 | 视频和边缘设备，大型目标不太重要时 | 2 至 7 倍 |
| `precise` | 仅处理缩放到 1920 的完整图像。大于 1920 的图像还会切分为 1920 切片，每批 8 个 | 无人机、卫星或检测图像中的小目标，且误检较少 | 1.9 至 4.5 倍 |

所有预设在 NVIDIA GPU 上都以 FP16 运行 Ultralytics 模型。`sahi predict` 命令通过 `--preset` 使用相同的预设，命令行中输入的选项优先。预设针对 SAHI 通过 Ultralytics 运行的模型（如 YOLO 和 RT-DETR）调优。其他模型只使用切片和批大小参数。

\* 与不使用预设的 `get_sliced_prediction`（逐个处理切片）相比，在 NVIDIA GPU 上使用 YOLO26 模型对无人机图像测得。提升幅度取决于 GPU 和模型。

预设假定模型以 640x640 训练。如果模型以其他尺寸训练，请同时传入 `image_size`。RT-DETR 模型以及未使用 `dynamic=True` 导出的模型，使用 `precise` 时可能漏检许多目标。`precise` 会把图像放大到 1920，这有助于检测小目标，但会让大型目标更难被找到，因此适合关注的目标较小时使用。

如需使用自己的参数，将其写入 YAML 文件并传入路径，`preset="my_preset.yaml"` 或 `--preset my_preset.yaml`。每一行都是可选的。例如，下面的文件使用 640 切片，并另外以 1920 运行完整图像：

```yaml
image_size: 640                # 每个切片的模型输入尺寸
half: true                     # FP16，仅用于 Ultralytics 模型
slice_height: 640
slice_width: 640
batch_size: 8                  # 每次前向推理的切片数
perform_standard_pred: true    # 同时对完整图像推理
standard_pred_image_size: 1920 # 完整图像的模型输入尺寸
```

## 下一步

- [快速开始](../quick-start.md)：开始使用 SAHI
- [模型集成](models.md)：将 SAHI 与检测框架配合使用
- [后处理后端](../postprocess/backends.md)：配置 NMS/NMM 后端以提升速度
