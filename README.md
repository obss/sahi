<div align="center">

<img width="110" alt="SAHI logo" src="https://raw.githubusercontent.com/obss/sahi/main/docs/images/sahi-logo.svg">

<h1>SAHI: Slicing Aided Hyper Inference</h1>

<p><b>Find the small objects your detector misses.</b><br>
A lightweight vision library for large scale object detection and instance segmentation,<br>
with one API for Ultralytics, HuggingFace, Roboflow, MMDetection, TorchVision and more.</p>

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
  <a href="https://obss.github.io/sahi/"><b>Documentation</b></a> ·
  <a href="#-quick-start"><b>Quick Start</b></a> ·
  <a href="docs/cli.md"><b>CLI</b></a> ·
  <a href="#-supported-frameworks"><b>Frameworks</b></a> ·
  <a href="https://ieeexplore.ieee.org/document/9897990"><b>Paper</b></a> ·
  <a href="https://github.com/obss/sahi/discussions"><b>Discussions</b></a>
</p>

🌐 [English](README.md) | 🇨🇳 [简体中文](docs/zh/README.md) | 🇹🇷 [Türkçe](docs/tr/README.md)

<img width="760" alt="SAHI sliced inference overview" src="https://raw.githubusercontent.com/obss/sahi/main/resources/sahi-sliced-inference-overview.avif">

</div>

## ✨ Why SAHI?

Object detectors are trained on images a few hundred pixels wide. Feed them a drone shot, a satellite tile or
a 4K camera frame and small objects shrink to a handful of pixels and vanish. SAHI fixes that **without
retraining**: it cuts the image into overlapping slices, runs your model on each one, and merges the results
back into clean full image predictions.

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>🔍 Small object detection</h4>
      Sliced inference finds objects that full image inference misses, with automatic slice sizes and smart
      merging (GREEDYNMM, NMM, NMS, LSNMS) across slice borders.
    </td>
    <td width="50%" valign="top">
      <h4>🧩 One API, many frameworks</h4>
      Swap between YOLO26, RT-DETR, RF-DETR, GroundingDINO, MMDetection, Detectron2, TorchVision and more by
      changing a single <code>model_type</code> argument.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>📊 COCO toolkit</h4>
      Slice, merge, split, filter and convert datasets, evaluate classwise AP and AR, and export error
      analysis plots in one command.
    </td>
    <td width="50%" valign="top">
      <h4>⚡ Built for production</h4>
      Batched slice inference, GPU accelerated postprocessing backends, video support, FiftyOne
      integration and a fully typed codebase.
    </td>
  </tr>
</table>

## 🚀 Quick Start

### Install

```bash
pip install sahi
```

Add your detection framework, for example with an extra:

```bash
pip install "sahi[ultralytics]"   # or transformers, roboflow, torchvision, all
```

### Sliced prediction in a few lines

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo26n.pt",
    confidence_threshold=0.3,
    device="cuda:0",  # or "cpu", "mps"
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

### Or straight from the command line

```bash
sahi predict --model_type ultralytics --model_path yolo26n.pt --source images/ --slice_height 512 --slice_width 512
```

<details>
<summary><b>Detailed installation per framework</b></summary>

<br>

- Install your desired version of pytorch and torchvision:

```console
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
```

(torch 2.1.2 is required for mmdet support):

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

## 🧩 Supported Frameworks

Every framework uses the same `AutoDetectionModel.from_pretrained()` call, only `model_type` changes.

| Framework          | `model_type`               | Notebook                                                                                                                                                                              |
| ------------------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| YOLO26 / YOLO11    | `ultralytics`              | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb)       |
| YOLO26-SEG         | `ultralytics`              | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb)       |
| YOLO26-OBB         | `ultralytics`              | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics.ipynb)       |
| YOLOE              | `yoloe`                    | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_ultralytics_yoloe.ipynb) |
| Roboflow / RF-DETR | `roboflow`                 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_roboflow.ipynb)          |
| RT-DETR v2         | `huggingface`              | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_huggingface.ipynb)       |
| RT-DETR            | `rtdetr`                   | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_rtdetr.ipynb)            |
| HuggingFace        | `huggingface`              | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_huggingface.ipynb)       |
| GroundingDINO      | `huggingface`              | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_groundingdino.ipynb)     |
| YOLOv5             | `yolov5`                   | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_yolov5.ipynb)            |
| MMDetection        | `mmdet`                    | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_mmdetection.ipynb)       |
| Detectron2         | `detectron2`               | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_detectron2.ipynb)        |
| TorchVision        | `torchvision`              | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/obss/sahi/blob/main/demo/inference_for_torchvision.ipynb)       |
| YOLOX              | Demo                       | [![HuggingFace Spaces](https://raw.githubusercontent.com/obss/sahi/main/resources/hf_spaces_badge.svg)](https://huggingface.co/spaces/fcakyon/sahi-yolox)                             |

Also available: `yolo-world`, `libreyolo` and `huggingface_segmentation`. See the [models guide](docs/guides/models.md).

## 🎬 See It in Action

<table>
  <tr>
    <th>Sliced prediction</th>
    <th>Error analysis</th>
    <th>Interactive inspection</th>
  </tr>
  <tr>
    <td><img width="300" alt="sahi predict" src="https://user-images.githubusercontent.com/34196005/149310540-e32f504c-6c9e-4691-8afd-59f3a1a457f0.gif"></td>
    <td><img width="300" alt="sahi analyse" src="https://user-images.githubusercontent.com/34196005/149537858-22b2e274-04e8-4e10-8139-6bdcea32feab.gif"></td>
    <td><img width="300" alt="sahi fiftyone" src="https://user-images.githubusercontent.com/34196005/149321540-e6ddd5f3-36dc-4267-8574-a985dd0c6578.gif"></td>
  </tr>
  <tr>
    <td>Framework agnostic sliced or standard prediction on images and <a href="https://github.com/obss/sahi/discussions/626">videos</a>. See the <a href="docs/predict.md">prediction API</a>.</td>
    <td>Classwise COCO metrics and <a href="https://github.com/obss/sahi/discussions/622">error analysis plots</a> by object size and error type.</td>
    <td>Explore and sort predictions by false positives with the <a href="docs/fiftyone.md">FiftyOne integration</a>.</td>
  </tr>
</table>

<div align="center">
  <a href="https://huggingface.co/spaces/fcakyon/sahi-yolox"><img width="600" src="https://user-images.githubusercontent.com/34196005/144092739-c1d9bade-a128-4346-947f-424ce00e5c4f.gif" alt="sahi-yolox demo"></a>
</div>

## 🛠️ Command Line Tools

| Command                                                      | What it does                                                                                     |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| [`sahi predict`](docs/cli.md#predict-command-usage)          | Sliced or standard prediction on images and videos with any supported model                      |
| [`sahi predict-fiftyone`](docs/cli.md#predict-fiftyone-command-usage) | Predict and explore the results in the [FiftyOne app](https://github.com/voxel51/fiftyone) |
| [`sahi coco slice`](docs/cli.md#coco-slice-command-usage)    | Slice COCO images and annotations, see [slicing utilities](docs/slicing.md)                      |
| [`sahi coco fiftyone`](docs/cli.md#coco-fiftyone-command-usage) | Compare several prediction results on a COCO dataset, ordered by misdetections               |
| [`sahi coco evaluate`](docs/cli.md#coco-evaluate-command-usage) | Classwise COCO AP and AR, see [COCO utilities](docs/coco.md)                                  |
| [`sahi coco analyse`](docs/cli.md#coco-analyse-command-usage) | Export error analysis plots                                                                     |
| [`sahi coco yolo`](docs/cli.md#coco-yolo-command-usage)      | Convert a COCO dataset to [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO format |

Need more control? The [COCO utilities guide](docs/coco.md) covers YOLO conversion, slicing, subsampling,
filtering, merging and splitting, and the [slicing guide](docs/slicing.md) covers every slicing parameter.

## 📚 Learning Resources

<details>
<summary><b>Tutorials, papers, articles and notebooks</b></summary>

<br>

| Resource                                                                                                                                            | Type       |
| --------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| [Introduction to SAHI](https://medium.com/codable/sahi-a-vision-library-for-performing-sliced-inference-on-large-images-small-objects-c8b086af3b80) | Blog Post  |
| [2025 Video Tutorial](https://www.youtube.com/watch?v=ILqMBah5ZvI) ⭐                                                                               | Video      |
| [Official Paper](https://ieeexplore.ieee.org/document/9897990) (ICIP 2022 oral)                                                                     | Paper      |
| [Pretrained Weights & ICIP 2022 Paper Files](https://github.com/fcakyon/small-object-detection-benchmark)                                           | Benchmark  |
| [Visualizing and Evaluating SAHI Predictions with FiftyOne](https://voxel51.com/blog/how-to-detect-small-objects/)                                  | Blog Post  |
| [Exploring SAHI on learnopencv.com](https://learnopencv.com/slicing-aided-hyper-inference/)                                                         | Article    |
| [Slicing Aided Hyper Inference Explained by Encord](https://encord.com/blog/slicing-aided-hyper-inference-explained/)                               | Article    |
| [Video Tutorial: SAHI for Small Object Detection](https://www.youtube.com/watch?v=UuOJKxn-M8&t=270s)                                                | Video      |
| [Satellite Object Detection](https://blog.ml6.eu/how-to-detect-small-objects-in-very-large-images-70234bab0f98)                                     | Blog Post  |
| [COCO Dataset Conversion](https://medium.com/codable/convert-any-dataset-to-coco-object-detection-format-with-sahi-95349e1fe2b7)                    | Blog Post  |
| [Kaggle Notebook](https://www.kaggle.com/remekkinas/sahi-slicing-aided-hyper-inference-yv5-and-yx)                                                  | Notebook   |
| [Error Analysis Plots & Evaluation](https://github.com/obss/sahi/discussions/622) ⭐                                                                | Discussion |
| [Interactive Result Visualization and Inspection](https://github.com/obss/sahi/discussions/624) ⭐                                                  | Discussion |
| [Video Inference Support](https://github.com/obss/sahi/discussions/626)                                                                             | Discussion |
| [Slicing Operation Notebook](demo/slicing.ipynb)                                                                                                    | Notebook   |
| [Complete Documentation](docs/index.md)                                                                                                             | Docs       |

</details>

## 🏆 Trusted by the Community

- 📜 Cited by **1200+ publications**, see the [list on Google Scholar](https://scholar.google.com/scholar?hl=en&as_sdt=2005&sciodt=0,5&cites=14065474760484865747&scipsc=&q=&scisbd=1)
- 🥇 Used by [competition winners](https://github.com/obss/sahi/discussions/688)
- 🤖 Ready for AI assistants: the docs are [indexed in Context7 MCP](https://context7.com/obss/sahi), ship an
  [llms.txt](https://context7.com/obss/sahi/llms.txt) and can be explored on [DeepWiki](https://deepwiki.com/obss/sahi).
  Add them to your workflow with the [Context7 MCP installation guide](https://github.com/upstash/context7#%EF%B8%8F-installation).

## 📖 Citation

If you use SAHI in your work, please cite:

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
<summary><b>Software citation (Zenodo)</b></summary>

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

## 🤝 Contributing

Contributions are welcome! Read the [Contributing Guide](CONTRIBUTING.md) to get started. Thank you 🙏 to
everyone who has helped build SAHI.

<p align="center">
  <a href="https://github.com/obss/sahi/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=obss/sahi" alt="Contributors">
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
