<div align="center">

<img width="110" alt="SAHI logo" src="https://raw.githubusercontent.com/obss/sahi/main/docs/images/sahi-logo.svg">

<h1>SAHI: 切片辅助高效推理</h1>

<p><b>找到检测器漏掉的小目标。</b><br>
一个轻量级的计算机视觉库，可实现大规模的目标检测和实例分割，<br>
用同一套 API 支持 Ultralytics、HuggingFace、Roboflow、MMDetection、TorchVision 等框架。</p>

<!-- Package -->
<p>
  <a href="https://pypi.org/project/sahi"><img src="https://img.shields.io/pypi/v/sahi?logo=pypi&logoColor=white&label=PyPI" alt="PyPI Version"></a>
  <a href="https://anaconda.org/conda-forge/sahi"><img src="https://img.shields.io/conda/vn/conda-forge/sahi?logo=anaconda&logoColor=white&label=conda-forge" alt="Conda Version"></a>
  <a href="https://pypi.org/project/sahi"><img src="https://img.shields.io/pypi/pyversions/sahi?logo=python&logoColor=white" alt="Python Versions"></a>
  <a href="https://pepy.tech/project/sahi"><img src="https://static.pepy.tech/badge/sahi" alt="Total Downloads"></a>
  <a href="https://pepy.tech/project/sahi"><img src="https://static.pepy.tech/badge/sahi/month" alt="Monthly Downloads"></a>
  <a href="https://github.com/obss/sahi/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/sahi" alt="License"></a>
</p>

<!-- Quality -->
<p>
  <a href="https://github.com/obss/sahi/actions/workflows/ci.yml"><img src="https://github.com/obss/sahi/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/obss/sahi/actions/workflows/publish_docs.yml"><img src="https://github.com/obss/sahi/actions/workflows/publish_docs.yml/badge.svg" alt="Docs"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/astral-sh/ty"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json" alt="ty"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
  <a href="https://github.com/j178/prek"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/j178/prek/master/docs/assets/badge-v0.json" alt="prek"></a>
  <a href="https://security.snyk.io/package/pip/sahi"><img src="https://img.shields.io/badge/Snyk_security-monitored-8A2BE2" alt="Known Vulnerabilities"></a>
  <a href="https://www.codefactor.io/repository/github/onuralpszr/sahi"><img src="https://www.codefactor.io/repository/github/onuralpszr/sahi/badge" alt="CodeFactor"></a>
</p>

<!-- Research & Community -->
<p>
  <a href="https://ieeexplore.ieee.org/document/9897990"><img src="https://img.shields.io/badge/ICIP_2022-Paper-orange?logo=ieee&logoColor=white" alt="ICIP 2022 Paper"></a>
  <a href="https://doi.org/10.5281/zenodo.5718950"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.5718950.svg" alt="Zenodo DOI"></a>
  <a href="https://scholar.google.com/scholar?cites=14065474760484865747"><img src="https://img.shields.io/badge/Citations-1200%2B-blue?logo=googlescholar&logoColor=white" alt="Citations"></a>
  <a href="https://github.com/obss/sahi/stargazers"><img src="https://img.shields.io/github/stars/obss/sahi?style=flat&logo=github" alt="GitHub Stars"></a>
  <a href="https://huggingface.co/spaces/fcakyon/sahi-yolox"><img src="https://raw.githubusercontent.com/obss/sahi/main/resources/hf_spaces_badge.svg" alt="HuggingFace Spaces"></a>
</p>

<!-- AI Tools -->
<p>
  <a href="https://context7.com/obss/sahi"><img src="https://img.shields.io/badge/Context7_MCP-Indexed-blue" alt="Context7 MCP"></a>
  <a href="https://context7.com/obss/sahi/llms.txt"><img src="https://img.shields.io/badge/llms.txt-available-brightgreen" alt="llms.txt"></a>
  <a href="https://deepwiki.com/obss/sahi"><img src="https://img.shields.io/badge/DeepWiki-Ask_AI-1f6feb" alt="Ask DeepWiki"></a>
</p>

<p>
  <a href="https://obss.github.io/sahi/zh/"><b>文档</b></a> ·
  <a href="#-快速开始"><b>快速开始</b></a> ·
  <a href="cli.md"><b>CLI</b></a> ·
  <a href="#-支持的框架"><b>框架</b></a> ·
  <a href="https://ieeexplore.ieee.org/document/9897990"><b>论文</b></a> ·
  <a href="https://github.com/obss/sahi/discussions"><b>讨论</b></a>
</p>

🌐 [English](../../README.md) | 🇨🇳 [简体中文](README.md) | 🇹🇷 [Türkçe](../tr/README.md)

<img width="760" alt="SAHI 切片推理概览" src="https://raw.githubusercontent.com/obss/sahi/main/resources/sahi-sliced-inference-overview.avif">

</div>

## ✨ 为什么选择 SAHI？

目标检测器通常在几百像素宽的图像上训练。当输入无人机航拍、卫星图块或 4K 摄像头画面时，小目标会缩小到只剩几个像素并消失。
SAHI **无需重新训练**即可解决这个问题：它将图像切分为相互重叠的切片，在每个切片上运行您的模型，再将结果合并为完整图像的预测。

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>🔍 小目标检测</h4>
      切片推理能找到整图推理漏掉的目标，支持自动切片尺寸，并在切片边界进行智能合并（GREEDYNMM、NMM、NMS、LSNMS）。
    </td>
    <td width="50%" valign="top">
      <h4>🧩 一套 API，多种框架</h4>
      只需修改一个 <code>model_type</code> 参数，即可在 YOLO26、RT-DETR、RF-DETR、GroundingDINO、MMDetection、Detectron2、TorchVision 等之间切换。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>📊 COCO 工具集</h4>
      对数据集进行切片、合并、拆分、筛选和转换，评估类级别 AP 和 AR，并一条命令导出误差分析图表。
    </td>
    <td width="50%" valign="top">
      <h4>⚡ 面向生产环境</h4>
      批量切片推理、GPU 加速的后处理后端、视频支持、FiftyOne 集成以及完整类型标注的代码库。
    </td>
  </tr>
</table>

## 🚀 快速开始

### 安装

```bash
pip install sahi
```

通过 extra 添加您的检测框架，例如：

```bash
pip install "sahi[ultralytics]"   # 或 transformers、roboflow、torchvision、all
```

### 几行代码实现切片预测

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo26n.pt",
    confidence_threshold=0.3,
    device="cuda:0",  # 或 "cpu"、"mps"
)

result = get_sliced_prediction(
    "demo/demo_data/small-vehicles1.jpeg",
    model,
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2,
)

result.export_visuals(export_dir="outputs/")
coco_predictions = result.to_coco_predictions(image_id=1)
```

### 或直接使用命令行

```bash
sahi predict --model_type ultralytics --model_path yolo26n.pt --source images/ --slice_height 512 --slice_width 512
```

<details>
<summary><b>各框架详细安装说明</b></summary>

<br>

- 安装您所需的 PyTorch 和 torchvision 版本：

```console
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
```

（为了获得 mmdet 框架的支持，您需要安装 torch 2.1.2 版本）：

```console
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

- Ultralytics:

```console
pip install ultralytics>=8.3.161
```

- HuggingFace:

```console
pip install transformers>=4.49.0 timm
```

- YOLOv5:

```console
pip install yolov5==7.0.14 sahi==0.12.1
```

- MMDetection:

```console
pip install mim
mim install mmdet==3.3.0
```

- Roboflow:

```console
pip install inference>=0.51.5 rfdetr>=1.6.2
```

</details>

## 🧩 支持的框架

所有框架都使用同一个 `AutoDetectionModel.from_pretrained()` 调用，只需更改 `model_type`。

| 框架               | `model_type`  | Notebook                                                                                                                                                                              |
| ------------------ | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| YOLO26 / YOLO11    | `ultralytics` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb)       |
| YOLO26-SEG         | `ultralytics` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb)       |
| YOLO26-OBB         | `ultralytics` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb)       |
| YOLOE              | `yoloe`       | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics_yoloe.ipynb) |
| Roboflow / RF-DETR | `roboflow`    | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_roboflow.ipynb)          |
| RT-DETR v2         | `huggingface` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_huggingface.ipynb)       |
| RT-DETR            | `rtdetr`      | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_rtdetr.ipynb)            |
| HuggingFace        | `huggingface` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_huggingface.ipynb)       |
| GroundingDINO      | `huggingface` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_groundingdino.ipynb)     |
| YOLOv5             | `yolov5`      | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_yolov5.ipynb)            |
| MMDetection        | `mmdet`       | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_mmdetection.ipynb)       |
| Detectron2         | `detectron2`  | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_detectron2.ipynb)        |
| TorchVision        | `torchvision` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_torchvision.ipynb)       |
| YOLOX              | Demo          | [![HuggingFace Spaces](https://raw.githubusercontent.com/obss/sahi/main/resources/hf_spaces_badge.svg)](https://huggingface.co/spaces/fcakyon/sahi-yolox)                             |

此外还支持：`yolo-world`、`libreyolo` 和 `huggingface_segmentation`。参见 [模型指南](guides/models.md)。

## 🎬 效果展示

<table>
  <tr>
    <th>切片预测</th>
    <th>误差分析</th>
    <th>交互式检查</th>
  </tr>
  <tr>
    <td><img width="300" alt="sahi predict" src="https://user-images.githubusercontent.com/34196005/149310540-e32f504c-6c9e-4691-8afd-59f3a1a457f0.gif"></td>
    <td><img width="300" alt="sahi analyse" src="https://user-images.githubusercontent.com/34196005/149537858-22b2e274-04e8-4e10-8139-6bdcea32feab.gif"></td>
    <td><img width="300" alt="sahi fiftyone" src="https://user-images.githubusercontent.com/34196005/149321540-e6ddd5f3-36dc-4267-8574-a985dd0c6578.gif"></td>
  </tr>
  <tr>
    <td>对图像和<a href="https://github.com/obss/sahi/discussions/626">视频</a>进行与框架无关的切片或标准预测。参见 <a href="predict.md">预测 API</a>。</td>
    <td>类级别 COCO 指标，以及按目标尺寸和错误类型划分的<a href="https://github.com/obss/sahi/discussions/622">误差分析图表</a>。</td>
    <td>通过 <a href="fiftyone.md">FiftyOne 集成</a>按误检排序浏览预测结果。</td>
  </tr>
</table>

<div align="center">
  <a href="https://huggingface.co/spaces/fcakyon/sahi-yolox"><img width="600" src="https://user-images.githubusercontent.com/34196005/144092739-c1d9bade-a128-4346-947f-424ce00e5c4f.gif" alt="sahi-yolox demo"></a>
</div>

## 🛠️ 命令行工具

| 命令 | 功能 |
| --- | --- |
| [`sahi predict`](cli.md#predict-command-usage) | 使用任意支持的模型对图像和视频进行切片或标准预测 |
| [`sahi predict-fiftyone`](cli.md#predict-fiftyone-command-usage) | 预测并在 [FiftyOne 应用](https://github.com/voxel51/fiftyone) 中探索结果 |
| [`sahi coco slice`](cli.md#coco-slice-command-usage) | 切片 COCO 图像和标注，参见 [切片工具](slicing.md) |
| [`sahi coco fiftyone`](cli.md#coco-fiftyone-command-usage) | 在 COCO 数据集上比较多个预测结果，按错误检测数量排序 |
| [`sahi coco evaluate`](cli.md#coco-evaluate-command-usage) | 类级别 COCO AP 和 AR，参见 [COCO 工具](coco.md) |
| [`sahi coco analyse`](cli.md#coco-analyse-command-usage) | 导出误差分析图表 |
| [`sahi coco yolo`](cli.md#coco-yolo-command-usage) | 将 COCO 数据集转换为 [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO 格式 |

需要更多控制？[COCO 工具指南](coco.md) 涵盖 YOLO 转换、切片、子采样、筛选、合并与拆分，[切片指南](slicing.md) 涵盖所有切片参数。

## 📚 学习资源

<details>
<summary><b>教程、论文、文章和 Notebook</b></summary>

<br>

| 资源 | 类型 |
| --- | --- |
| [SAHI 简介](https://medium.com/codable/sahi-a-vision-library-for-performing-sliced-inference-on-large-images-small-objects-c8b086af3b80) | 博客文章 |
| [视频教程（2025年）](https://www.youtube.com/watch?v=ILqMBah5ZvI) ⭐ | 视频 |
| [官方论文](https://ieeexplore.ieee.org/document/9897990) (ICIP 2022 oral) | 论文 |
| [预训练权重 和 ICIP 2022 论文文件](https://github.com/fcakyon/small-object-detection-benchmark) | 基准测试 |
| [使用 FiftyOne 可视化并评估 SAHI 的预测结果](https://voxel51.com/blog/how-to-detect-small-objects/) | 博客文章 |
| [《探索 SAHI》-- learnopencv.com](https://learnopencv.com/slicing-aided-hyper-inference/) | 文章 |
| [Encord 对 Slicing Aided Hyper Inference（SAHI）的解读](https://encord.com/blog/slicing-aided-hyper-inference-explained/) | 文章 |
| [视频教程：SAHI 在小目标检测中的应用](https://www.youtube.com/watch?v=UuOJKxn-M8&t=270s) | 视频 |
| [卫星图像目标检测](https://blog.ml6.eu/how-to-detect-small-objects-in-very-large-images-70234bab0f98) | 博客文章 |
| [COCO 数据集转换](https://medium.com/codable/convert-any-dataset-to-coco-object-detection-format-with-sahi-95349e1fe2b7) | 博客文章 |
| [Kaggle notebook](https://www.kaggle.com/remekkinas/sahi-slicing-aided-hyper-inference-yv5-and-yx) | Notebook |
| [误差分析绘图 & 评估](https://github.com/obss/sahi/discussions/622) ⭐ | 讨论 |
| [交互式结果可视化与检查](https://github.com/obss/sahi/discussions/624) ⭐ | 讨论 |
| [视频推理支持](https://github.com/obss/sahi/discussions/626) | 讨论 |
| [切片操作 Notebook](https://github.com/obss/sahi/blob/main/demo/slicing.ipynb) | Notebook |
| [完整文档](index.md) | 文档 |

</details>

## 🏆 社区认可

- 📜 被 **1200+ 篇论文**引用，参见 [Google Scholar 列表](https://scholar.google.com/scholar?hl=en&as_sdt=2005&sciodt=0,5&cites=14065474760484865747&scipsc=&q=&scisbd=1)
- 🥇 被[竞赛获奖者](https://github.com/obss/sahi/discussions/688)使用
- 🤖 为 AI 助手做好准备：文档已在 [Context7 MCP 中建立索引](https://context7.com/obss/sahi)，提供
  [llms.txt](https://context7.com/obss/sahi/llms.txt)，并可在 [DeepWiki](https://deepwiki.com/obss/sahi) 上探索。
  通过 [Context7 MCP 安装指南](https://github.com/upstash/context7#%EF%B8%8F-installation) 将其加入您的工作流程。

## 📖 引用

如果您在工作中使用了 SAHI，请如下引用：

```bibtex
@article{akyon2022sahi,
  title={Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection},
  author={Akyon, Fatih Cagatay and Altinuc, Sinan Onur and Temizel, Alptekin},
  journal={2022 IEEE International Conference on Image Processing (ICIP)},
  doi={10.1109/ICIP46576.2022.9897990},
  pages={966-970},
  year={2022}
}
```

<details>
<summary><b>软件引用（Zenodo）</b></summary>

```bibtex
@software{obss2021sahi,
  author       = {Akyon, Fatih Cagatay and Cengiz, Cemil and Altinuc, Sinan Onur and Cavusoglu, Devrim and Sahin, Kadir and Eryuksel, Ogulcan and Sezer, Onuralp},
  title        = {{SAHI: A lightweight vision library for performing large scale object detection and instance segmentation}},
  month        = nov,
  year         = 2021,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.5718950},
  url          = {https://doi.org/10.5281/zenodo.5718950}
}
```

</details>

## 🤝 贡献

欢迎贡献！请阅读 [贡献指南](contributing.md) 开始参与。感谢 🙏 所有帮助构建 SAHI 的贡献者。

<p align="center">
  <a href="https://github.com/obss/sahi/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=obss/sahi" alt="贡献者">
  </a>
</p>

<p align="center">
  <a href="https://star-history.com/#obss/sahi&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=obss/sahi&type=Date&theme=dark">
      <img width="600" alt="Star History Chart" src="https://api.star-history.com/svg?repos=obss/sahi&type=Date">
    </picture>
  </a>
</p>
