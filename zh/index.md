---
hide:
  - navigation
  - toc
tags:
  - getting-started
  - object-detection
  - small-object-detection
  - slicing
  - instance-segmentation
---

<div align="center">
<img width="90" alt="SAHI logo" src="https://raw.githubusercontent.com/obss/sahi/main/docs/images/sahi-logo.svg">
<h1>
  SAHI: 切片辅助高效推理
</h1>

<h4>
  用于大规模目标检测和实例分割的轻量级视觉库
</h4>

<h4>
    <img width="700" alt="teaser" src="https://raw.githubusercontent.com/obss/sahi/main/resources/sliced_inference.gif">
</h4>

<div>
    <a href="https://pepy.tech/project/sahi"><img src="https://pepy.tech/badge/sahi" alt="下载量"></a>
    <a href="https://pepy.tech/project/sahi"><img src="https://pepy.tech/badge/sahi/month" alt="月下载量"></a>
    <a href="https://github.com/obss/sahi/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/sahi" alt="许可证"></a>
    <a href="https://badge.fury.io/py/sahi"><img src="https://badge.fury.io/py/sahi.svg" alt="PyPI 版本"></a>
    <a href="https://anaconda.org/conda-forge/sahi"><img src="https://anaconda.org/conda-forge/sahi/badges/version.svg" alt="Conda 版本"></a>
    <a href="https://github.com/obss/sahi/actions/workflows/ci.yml"><img src="https://github.com/obss/sahi/actions/workflows/ci.yml/badge.svg" alt="持续集成"></a>
    <a href="https://github.com/obss/sahi/actions/workflows/ci.yml"><img src="https://img.shields.io/badge/coverage-97%25%2B-brightgreen?logo=pytest&logoColor=white" alt="覆盖率"></a>
    <a href="https://api.reuse.software/info/github.com/obss/sahi"><img src="https://api.reuse.software/badge/github.com/obss/sahi" alt="REUSE 合规"></a>
  <br>
    <a href="https://context7.com/obss/sahi"><img src="https://img.shields.io/badge/Context7%20MCP-Indexed-blue" alt="Context7 MCP"></a>
    <a href="https://context7.com/obss/sahi/llms.txt"><img src="https://img.shields.io/badge/llms.txt-✓-brightgreen" alt="llms.txt"></a>
    <a href="https://ieeexplore.ieee.org/document/9897990"><img src="https://img.shields.io/badge/DOI-10.1109%2FICIP46576.2022.9897990-orange.svg" alt="DOI"></a>
    <a href="https://arxiv.org/abs/2202.06934"><img src="https://img.shields.io/badge/arXiv-2202.06934-b31b1b.svg" alt="arXiv"></a>
    <a href="https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="在 Colab 打开"></a>
    <a href="https://huggingface.co/spaces/fcakyon/sahi-yolox"><img src="https://raw.githubusercontent.com/obss/sahi/main/resources/hf_spaces_badge.svg" alt="HuggingFace Spaces"></a>
</div>
</div>

## 什么是 SAHI？

你是否曾放大一张无人机照片，发现检测器漏掉了一辆车？检测器会把大图缩小到几百像素，小目标也随之变小，直到什么都检测不到。

SAHI（Slicing Aided Hyper Inference，切片辅助高效推理）能把它们找回来。它将图像切成相互重叠的切片，在每个切片上运行**你自己的模型**，再把结果合并回完整图像。无需重新训练，只要几行代码：

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained("ultralytics", "yolo26n.pt", preset="balanced")
result = get_sliced_prediction("image.jpg", model)
result.export_visuals(export_dir="results/")
```

数据同样亮眼。在 VisDrone 和 xView 航拍数据集上，SAHI 使 FCOS、VFNet 和 TOOD 的检测 AP 最多分别提高 6.8%、5.1% 和 5.3%。结合切片辅助微调后，累计提升分别达到 12.7%、13.4% 和 14.5%。

SAHI 可与 [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8)、[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11)、[Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26)、HuggingFace Transformers（检测、分割）、RT-DETR、TorchVision、MMDetection、Detectron2、YOLOv5、YOLOE、YOLO-World 和 Roboflow RF-DETR 等模型一起使用。

从下面选一张卡片，享受寻找小目标的乐趣吧！🔍

<div class="grid cards" markdown>

-   :material-clock-fast:{ .lg .middle } **快速开始**

    ---

    使用 pip 安装 `sahi`，几分钟即可上手。

    [:octicons-arrow-right-24: 快速开始](quick-start.md)

-   :material-lightbulb-outline:{ .lg .middle } **工作原理**

    ---

    了解切片算法、使用场景和调优方法。

    [:octicons-arrow-right-24: 切片推理](guides/sliced-inference.md)

-   :material-puzzle-outline:{ .lg .middle } **模型集成**

    ---

    将 SAHI 与 Ultralytics、HuggingFace、MMDetection、TorchVision 等框架配合使用。

    [:octicons-arrow-right-24: 所有模型](guides/models.md)

-   :material-image:{ .lg .middle } **预测**

    ---

    使用 SAHI 对新图片、视频和流进行预测。

    [:octicons-arrow-right-24: 了解更多](predict.md)

-   :material-content-cut:{ .lg .middle } **切片**

    ---

    学习如何对大图像和数据集进行切片以进行推理。

    [:octicons-arrow-right-24: 了解更多](slicing.md)

-   :material-database:{ .lg .middle } **COCO 工具**

    ---

    处理 COCO 格式数据集，包括创建、拆分和过滤。

    [:octicons-arrow-right-24: 了解更多](coco.md)

-   :material-console:{ .lg .middle } **命令行工具**

    ---

    通过命令行使用 SAHI 进行预测和数据集操作。

    [:octicons-arrow-right-24: 了解更多](cli.md)

-   :material-eye:{ .lg .middle } **FiftyOne**

    ---

    交互式探索和比较检测结果。

    [:octicons-arrow-right-24: 了解更多](fiftyone.md)

-   :material-notebook:{ .lg .middle } **Notebooks**

    ---

    为所有支持的框架提供动手实践的 Colab notebooks。

    [:octicons-arrow-right-24: 浏览 notebooks](notebooks.md)

</div>
