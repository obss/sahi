<div align="center">

<img width="110" alt="SAHI logo" src="https://raw.githubusercontent.com/obss/sahi/main/docs/images/sahi-logo.svg">

<h1>SAHI: Slicing Aided Hyper Inference</h1>

<p><b>Dedektörünüzün kaçırdığı küçük nesneleri bulun.</b><br>
Geniş ölçekli object detection ve instance segmentation için hafif bir bilgisayarlı görü kütüphanesi,<br>
Ultralytics, HuggingFace, Roboflow, MMDetection, TorchVision ve daha fazlası için tek bir API ile.</p>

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
  <a href="https://obss.github.io/sahi/tr/"><b>Dokümantasyon</b></a> ·
  <a href="#-hızlı-başlangıç"><b>Hızlı Başlangıç</b></a> ·
  <a href="cli.md"><b>CLI</b></a> ·
  <a href="#-desteklenen-kütüphaneler"><b>Kütüphaneler</b></a> ·
  <a href="https://ieeexplore.ieee.org/document/9897990"><b>Makale</b></a> ·
  <a href="https://github.com/obss/sahi/discussions"><b>Tartışmalar</b></a>
</p>

🌐 [English](../../README.md) | 🇨🇳 [简体中文](../zh/README.md) | 🇹🇷 [Türkçe](README.md)

<img width="760" alt="SAHI sliced inference genel bakış" src="https://raw.githubusercontent.com/obss/sahi/main/resources/sahi-sliced-inference-overview.avif">

</div>

## ✨ Neden SAHI?

Nesne dedektörleri birkaç yüz piksel genişliğindeki görsellerle eğitilir. Onlara bir drone çekimi, bir uydu
karesi ya da 4K bir kamera görüntüsü verdiğinizde küçük nesneler birkaç piksele küçülür ve kaybolur. SAHI bunu
**yeniden eğitim gerektirmeden** çözer: görseli üst üste binen dilimlere böler, modelinizi her dilimde çalıştırır
ve sonuçları temiz, tam görsel tahminlerinde birleştirir.

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>🔍 Küçük nesne tespiti</h4>
      Sliced inference, tam görsel inference'ın kaçırdığı nesneleri bulur; otomatik dilim boyutları ve dilim
      sınırlarında akıllı birleştirme (GREEDYNMM, NMM, NMS, LSNMS) sunar.
    </td>
    <td width="50%" valign="top">
      <h4>🧩 Tek API, birçok kütüphane</h4>
      Tek bir <code>model_type</code> argümanını değiştirerek YOLO26, RT-DETR, RF-DETR, GroundingDINO,
      MMDetection, Detectron2, TorchVision ve daha fazlası arasında geçiş yapın.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>📊 COCO araç seti</h4>
      Veri kümelerini dilimleyin, birleştirin, bölün, filtreleyin ve dönüştürün; sınıf bazında AP ve AR
      değerlendirin ve hata analizi grafiklerini tek komutla dışa aktarın.
    </td>
    <td width="50%" valign="top">
      <h4>⚡ Üretim için hazır</h4>
      Toplu dilim inference'ı, GPU hızlandırmalı postprocess backend'leri, video desteği, FiftyOne
      entegrasyonu ve tamamen tiplendirilmiş bir kod tabanı.
    </td>
  </tr>
</table>

## 🚀 Hızlı Başlangıç

### Kurulum

```bash
pip install sahi
```

Tespit kütüphanenizi bir extra ile ekleyin, örneğin:

```bash
pip install "sahi[ultralytics]"   # veya transformers, roboflow, torchvision, all
```

### Birkaç satırda sliced tahmin

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo26n.pt",
    confidence_threshold=0.3,
    device="cuda:0",  # veya "cpu", "mps"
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

### Ya da doğrudan komut satırından

```bash
sahi predict --model_type ultralytics --model_path yolo26n.pt --source images/ --slice_height 512 --slice_width 512
```

<details>
<summary><b>Kütüphane bazında detaylı kurulum</b></summary>

<br>

- İstediğiniz pytorch ve torchvision sürümünü yükleyin:

```console
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
```

(mmdet desteği için torch 2.1.2 gereklidir):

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

## 🧩 Desteklenen Kütüphaneler

Her kütüphane aynı `AutoDetectionModel.from_pretrained()` çağrısını kullanır, yalnızca `model_type` değişir.

| Kütüphane          | `model_type`  | Notebook                                                                                                                                                                              |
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

Ayrıca kullanılabilir: `yolo-world`, `libreyolo` ve `huggingface_segmentation`. Bkz. [model kılavuzu](guides/models.md).

## 🎬 İş Başında

<table>
  <tr>
    <th>Sliced tahmin</th>
    <th>Hata analizi</th>
    <th>Etkileşimli inceleme</th>
  </tr>
  <tr>
    <td><img width="300" alt="sahi predict" src="https://user-images.githubusercontent.com/34196005/149310540-e32f504c-6c9e-4691-8afd-59f3a1a457f0.gif"></td>
    <td><img width="300" alt="sahi analyse" src="https://user-images.githubusercontent.com/34196005/149537858-22b2e274-04e8-4e10-8139-6bdcea32feab.gif"></td>
    <td><img width="300" alt="sahi fiftyone" src="https://user-images.githubusercontent.com/34196005/149321540-e6ddd5f3-36dc-4267-8574-a985dd0c6578.gif"></td>
  </tr>
  <tr>
    <td>Görseller ve <a href="https://github.com/obss/sahi/discussions/626">videolar</a> üzerinde kütüphaneden bağımsız sliced veya standart tahmin. Bkz. <a href="predict.md">prediction API</a>.</td>
    <td>Sınıf bazında COCO metrikleri ve nesne boyutuna ve hata tipine göre <a href="https://github.com/obss/sahi/discussions/622">hata analizi grafikleri</a>.</td>
    <td><a href="fiftyone.md">FiftyOne entegrasyonu</a> ile tahminleri yanlış pozitiflere göre sıralayarak inceleyin.</td>
  </tr>
</table>

<div align="center">
  <a href="https://huggingface.co/spaces/fcakyon/sahi-yolox"><img width="600" src="https://user-images.githubusercontent.com/34196005/144092739-c1d9bade-a128-4346-947f-424ce00e5c4f.gif" alt="sahi-yolox demo"></a>
</div>

## 🛠️ Komut Satırı Araçları

| Komut | Ne yapar |
| --- | --- |
| [`sahi predict`](cli.md#predict-command-usage) | Desteklenen herhangi bir modelle görsel ve videolarda sliced veya standart tahmin |
| [`sahi predict-fiftyone`](cli.md#predict-fiftyone-command-usage) | Tahmin edin ve sonuçları [FiftyOne uygulamasında](https://github.com/voxel51/fiftyone) inceleyin |
| [`sahi coco slice`](cli.md#coco-slice-command-usage) | COCO görsellerini ve annotation'larını dilimleyin, bkz. [dilimleme araçları](slicing.md) |
| [`sahi coco fiftyone`](cli.md#coco-fiftyone-command-usage) | Bir COCO veri kümesindeki birden fazla tahmin sonucunu yanlış tespit sayısına göre karşılaştırın |
| [`sahi coco evaluate`](cli.md#coco-evaluate-command-usage) | Sınıf bazında COCO AP ve AR, bkz. [COCO araçları](coco.md) |
| [`sahi coco analyse`](cli.md#coco-analyse-command-usage) | Hata analizi grafiklerini dışa aktarın |
| [`sahi coco yolo`](cli.md#coco-yolo-command-usage) | Bir COCO veri kümesini [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO formatına dönüştürün |

Daha fazla kontrol mü gerekiyor? [COCO araçları kılavuzu](coco.md) YOLO dönüştürme, dilimleme, alt örnekleme,
filtreleme, birleştirme ve bölmeyi; [dilimleme kılavuzu](slicing.md) ise tüm dilimleme parametrelerini kapsar.

## 📚 Öğrenme Kaynakları

<details>
<summary><b>Eğitimler, makaleler, yazılar ve notebook'lar</b></summary>

<br>

| Kaynak | Tip |
| --- | --- |
| [SAHI'ye Giriş](https://medium.com/codable/sahi-a-vision-library-for-performing-sliced-inference-on-large-images-small-objects-c8b086af3b80) | Blog Yazısı |
| [2025 Video Öğretici](https://www.youtube.com/watch?v=ILqMBah5ZvI) ⭐ | Video |
| [Resmi Makale](https://ieeexplore.ieee.org/document/9897990) (ICIP 2022 oral) | Makale |
| [Ön Eğitimli Ağırlıklar & ICIP 2022 Makale Dosyaları](https://github.com/fcakyon/small-object-detection-benchmark) | Benchmark |
| [FiftyOne ile SAHI Tahminlerini Görselleştirme ve Değerlendirme](https://voxel51.com/blog/how-to-detect-small-objects/) | Blog Yazısı |
| [SAHI'yi İnceleme, learnopencv.com](https://learnopencv.com/slicing-aided-hyper-inference/) | Makale |
| [Encord Tarafından Açıklanan Slicing Aided Hyper Inference](https://encord.com/blog/slicing-aided-hyper-inference-explained/) | Makale |
| [Video Öğretici: Küçük Nesne Tespiti İçin SAHI](https://www.youtube.com/watch?v=UuOJKxn-M8&t=270s) | Video |
| [Uydu Görüntülerinde Nesne Tespiti](https://blog.ml6.eu/how-to-detect-small-objects-in-very-large-images-70234bab0f98) | Blog Yazısı |
| [COCO Veri Kümesi Dönüştürme](https://medium.com/codable/convert-any-dataset-to-coco-object-detection-format-with-sahi-95349e1fe2b7) | Blog Yazısı |
| [Kaggle Notebook](https://www.kaggle.com/remekkinas/sahi-slicing-aided-hyper-inference-yv5-and-yx) | Notebook |
| [Hata Analizi Grafikleri & Değerlendirme](https://github.com/obss/sahi/discussions/622) ⭐ | Tartışma |
| [Etkileşimli Sonuç Görselleştirme ve İnceleme](https://github.com/obss/sahi/discussions/624) ⭐ | Tartışma |
| [Video Inference Desteği](https://github.com/obss/sahi/discussions/626) | Tartışma |
| [Dilimleme Operasyonları Notebook'u](https://github.com/obss/sahi/blob/main/demo/slicing.ipynb) | Notebook |
| [Tam Dokümantasyon](index.md) | Doküman |

</details>

## 🏆 Topluluk Tarafından Güveniliyor

- 📜 **1200+ yayında** atıf aldı, bkz. [Google Scholar listesi](https://scholar.google.com/scholar?hl=en&as_sdt=2005&sciodt=0,5&cites=14065474760484865747&scipsc=&q=&scisbd=1)
- 🥇 [Yarışma kazananları](https://github.com/obss/sahi/discussions/688) tarafından kullanılıyor
- 🤖 Yapay zeka asistanlarına hazır: dokümantasyon [Context7 MCP'de indekslendi](https://context7.com/obss/sahi), bir
  [llms.txt](https://context7.com/obss/sahi/llms.txt) sunuyor ve [DeepWiki](https://deepwiki.com/obss/sahi) üzerinde keşfedilebilir.
  [Context7 MCP kurulum kılavuzu](https://github.com/upstash/context7#%EF%B8%8F-installation) ile iş akışınıza ekleyin.

## 📖 Atıf (Citation)

SAHI'yi çalışmalarınızda kullanıyorsanız lütfen şu şekilde atıfta bulunun:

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
<summary><b>Yazılım atfı (Zenodo)</b></summary>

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

## 🤝 Katkıda Bulunma

Katkılarınızı memnuniyetle karşılıyoruz! Başlamak için [Katkıda Bulunma Kılavuzunu](contributing.md) okuyun.
SAHI'yi geliştirmeye yardım eden herkese teşekkürler 🙏

<p align="center">
  <a href="https://github.com/obss/sahi/graphs/contributors">
    <img src="https://contrib.rocks/image?repo=obss/sahi" alt="Katkıda bulunanlar">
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
