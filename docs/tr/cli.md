---
tags:
  - cli
  - inference
  - coco
  - slicing
  - evaluation
  - fiftyone
---

# CLI Komutları

SAHI, object detection görevleri için kapsamlı bir komut satırı arayüzü (CLI) sunar. Bu kılavuz, tüm kullanılabilir komutları ayrıntılı örnekler ve seçeneklerle kapsar.

## `predict` komutunun kullanımı { #predict-command-usage }

Daha iyi küçük nesne tespiti (small object detection) amacıyla Sliced Inference kullanarak görseller veya videolar üzerinde object detection inference gerçekleştirin.

### Temel Kullanım

```bash
sahi predict --source image/file/or/folder --model_path path/to/model --model_config_path path/to/config
```

Bu işlem varsayılan parametrelerle Sliced Inference gerçekleştirir ve prediction görsellerini `runs/predict/exp` klasörüne aktarır.

### Video Girdisi Desteği

SAHI, aynı komut yapısıyla video inference desteği sunar:

```bash
sahi predict --model_path yolo26s.pt --model_type ultralytics --source video.mp4
```

#### Gerçek Zamanlı Video Görselleştirmesi

`--view_video` bayrağı ile inference sırasında video oluşturmayı izleyin:

```bash
sahi predict --model_path yolo26s.pt --model_type ultralytics --source video.mp4 --view_video
```

**Klavye Kontrolleri:**

- **`D`** - 100 kare ileri
- **`A`** - 100 kare geri
- **`G`** - 20 kare ileri
- **`F`** - 20 kare geri
- **`Esc`** - İzleyiciden çıkış

> **İpucu:** `--view_video` yavaşsa, 20 karelik aralıkları atlamak için `--frame_skip_interval=20` ekleyin.

### Gelişmiş Dilimleme Parametreleri

Optimum tespit için dilimleme davranışını özelleştirin:

```bash
sahi predict --slice_width 512 --slice_height 512 \
  --overlap_height_ratio 0.1 --overlap_width_ratio 0.1 \
  --model_confidence_threshold 0.25 \
  --source image/file/or/folder \
  --model_path path/to/model \
  --model_config_path path/to/config
```

#### Sınıfları Hariç Tutma

İhtiyacınız olmayan sınıfları adlarıyla veya id'leriyle hariç tutun:

```bash
sahi predict --exclude_classes_by_name "[car,truck]" --source image/file/or/folder --model_path path/to/model
sahi predict --exclude_classes_by_id "[0,2]" --source image/file/or/folder --model_path path/to/model
```

#### Model Konfigürasyonu

**Tespit Framework'ü:**

- `--model_type mmdet` - MMDetection modelleri için
- `--model_type ultralytics` - Ultralytics/YOLOv5/YOLO11/YOLO26 modelleri için
- `--model_type huggingface` - HuggingFace modelleri için
- `--model_type torchvision` - Torchvision modelleri için

**Confidence Threshold (Güven Eşiği):**

- `--model_confidence_threshold 0.25` - Tespitler için minimum güven skorunu belirler

**Cihaz ve Boyut:**

- `--model_device cuda:0` - Modelin çalışacağı cihaz. Vermezseniz SAHI seçer
- `--image_size 640` - Model girdi boyutu
- `--batch_size 8` - Tek seferde işlenen dilim sayısı. GPU'da daha hızlıdır
- `--standard_pred_image_size 1920` - Tam görsel için model girdi boyutu

#### Postprocessing Seçenekleri

**Postprocess Tipi:**

- `--postprocess_type GREEDYNMM` - Greedy non-maximum merging (varsayılan)
- `--postprocess_type NMM` - Örtüşen kutu zincirlerini de takip eden birleştirme
- `--postprocess_type LSNMS` - Deneyseldir, `lsnms` paketini ve `--postprocess_match_metric IOU` seçeneğini gerektirir
- `--postprocess_type NMS` - Standart non-maximum suppression
- `--postprocess_type STITCH` - Bütün kutuları tutar, dilim kenarında kesilenleri eler veya birleştirir

**Eşleşme Metrikleri:**

- `--postprocess_match_metric IOS` - Intersection over smaller area (varsayılan)
- `--postprocess_match_metric IOU` - Intersection over union

**Ek Seçenekler:**

- `--postprocess_match_threshold 0.5` - Eşleşme eşiğini belirler
- `--postprocess_class_agnostic` - Postprocessing sırasında kategori ID'lerini göz ardı eder
- `--force_postprocess_type` - Düşük güven eşiğinde seçilen türü korur. Aksi halde SAHI 0.1'in altında IOU ile NMS'e geçer

#### Dışa Aktarma Seçenekleri

**Görsel Dışa Aktarımlar:**

- `--novisual` - Prediction görselleştirme dışa aktarımlarını devre dışı bırakır
- `--visual_export_format JPG` - Dışa aktarma formatını belirler (JPG, PNG vb.)
- `--visual_bbox_thickness 2` - Kutu çizgilerinin kalınlığı
- `--visual_text_size 0.5` - Etiket yazısının boyutu
- `--visual_text_thickness 1` - Etiket yazısının kalınlığı
- `--visual_hide_labels` - Etiketleri gizler
- `--visual_hide_conf` - Skorları gizler

**Veri Dışa Aktarımları:**

- `--export_pickle` - Prediction pickle dosyalarını dışa aktarır
- `--export_crop` - Kırpılmış tespitleri dışa aktarır

**Yazdırılan Bilgiler:**

- `--verbose 0` - Dilim sayısını ve tahmin sürelerini yazdırmaz
- `--verbose 2` - Her adımın ne kadar sürdüğünü de yazdırır

#### Inference Modları

SAHI varsayılan olarak çok aşamalı inference gerçekleştirir (hem standart hem sliced prediction):

- `--no_sliced_prediction` - Sliced inference'ı devre dışı bırakır (yalnızca standart)
- `--no_standard_prediction` - Standart inference'ı devre dışı bırakır (yalnızca sliced)
- `--preset balanced` - Bir [ön ayarın](guides/sliced-inference.md#presets) değerlerini kullanır: `balanced`, `fast`, `precise` veya bir YAML dosyası

### COCO Veri Kümesi Değerlendirmesi

Değerlendirme amacıyla bir COCO annotation dosyası kullanarak tahmin yürütün:

```bash
sahi predict --dataset_json_path dataset.json \
  --source path/to/coco/image/folder \
  --model_path path/to/model
```

`--dataset_json_path` eklendiğinde tahminler ayrıca bir COCO JSON dosyası olarak `runs/predict/exp/result.json` yoluna aktarılır. Ardından şunları kullanabilirsiniz:

- `sahi coco evaluate` - COCO değerlendirme metriklerini hesaplar
- `sahi coco analyse` - Detaylı hata analizi grafiklerini oluşturur

### İlerleme Raporlama

Inference ilerlemesini takip etmek için bir ilerleme çubuğunu etkinleştirin:

```bash
sahi predict --model_path path/to/model --source images/ \
  --slice_width 512 --slice_height 512 --progress_bar
```

> **Not:** `--progress_bar` bayrağı CLI görsel ilerlemesini kontrol eder. `progress_callback` parametresi Python API'sinde mevcuttur ancak CLI seçeneği olarak sunulmamıştır.

---

## `predict-fiftyone` komutunun kullanımı { #predict-fiftyone-command-usage }

Sliced Inference gerçekleştirin ve sonuçları FiftyOne uygulaması kullanarak etkileşimli olarak görselleştirin.

### Temel Kullanım

```bash
sahi predict-fiftyone --image_dir image/file/or/folder \
  --dataset_json_path dataset.json \
  --model_path path/to/model \
  --model_config_path path/to/config
```

Bu işlem varsayılan parametrelerle Sliced Inference gerçekleştirir ve etkileşimli inceleme için FiftyOne uygulamasını başlatır.

### Ek Parametreler

[`sahi predict`](#predict-command-usage) komutundaki tüm parametreler desteklenmektedir.

---

## `coco fiftyone` komutunun kullanımı { #coco-fiftyone-command-usage }

FiftyOne kullanıcı arayüzünü kullanarak COCO veri kümenizdeki birden fazla tespit sonucunu görselleştirin ve karşılaştırın.

### Temel Kullanım

Tahminlerinizi [COCO result JSON formatına](https://cocodataset.org/#format-results) dönüştürmeniz gerekir. Bu formatı oluşturmak için [`sahi predict`](#predict-command-usage) komutunu kullanın.

```bash
sahi coco fiftyone --image_dir dir/to/images \
  --dataset_json_path dataset.json \
  cocoresult1.json cocoresult2.json
```

Bu komut, veri kümesini görselleştiren ve yanlış tespitlere göre sıralanmış 2 tespit sonucunu karşılaştıran bir FiftyOne uygulamasını açar.

### Seçenekler

- `--iou_thresh 0.5` - FP/TP sınıflandırması için IOU eşiğini belirler

---

## `coco slice` komutunun kullanımı { #coco-slice-command-usage }

Büyük görselleri ve COCO formatındaki annotation'larını daha küçük dilimlere (tiles) dilimleyin.

### Temel Kullanım

```bash
sahi coco slice --image_dir dir/to/images \
  --dataset_json_path dataset.json
```

Görselleri ve COCO annotation'larını dilimler, çıktı klasörüne dışa aktarır.

### Parametreler

**Dilim Boyutları:**

- `--slice_size 512` - Dilim yüksekliği ve genişliğini belirler (varsayılan: 512)

**Örtüşme (Overlap):**

- `--overlap_ratio 0.2` - Yükseklik/genişlik için örtüşme oranını belirler (varsayılan: 0.2)

**Filtreleme:**

- `--ignore_negative_samples` - Annotation içermeyen görselleri hariç tutar
- `--min_area_ratio 0.1` - Bir dilimde alanının bu orandan azı kalan annotation'ları çıkarır (varsayılan: 0.1)

**Çıktı:**

- `--output_dir output/folder` - Çıktı dizinini belirtir

---

## `coco yolo` komutunun kullanımı { #coco-yolo-command-usage }

COCO formatındaki veri kümelerini Ultralytics ile eğitim için YOLO formatına dönüştürün.

> **Windows Kullanıcıları:** Sembolik bağlantıları (symlinks) düzgün oluşturmak için Anaconda komut istemini veya Windows CMD'yi **yönetici olarak** açın.

### Temel Kullanım

```bash
sahi coco yolo --image_dir dir/to/images \
  --dataset_json_path dataset.json \
  --train_split 0.9
```

COCO veri kümesini YOLO formatına dönüştürür ve `runs/coco2yolo/exp` klasörüne aktarır.

### Parametreler

- `--train_split 0.9` - Eğitim bölme oranını belirler (varsayılan: 0.9)
- `--project output/folder` - Çıktı dizinini belirtir
- `--name exp` - Çalışma klasörünün adını belirtir (varsayılan: `exp`)
- `--seed 1` - Bölme işleminin rastgelelik tohumunu belirler (varsayılan: 1)
- `--disable_symlink` - Görsellere bağlantı vermek yerine onları kopyalar, Google Colab için gereklidir

---

## `coco evaluate` komutunun kullanımı { #coco-evaluate-command-usage }

Tahminleriniz için COCO değerlendirme metriklerini (mAP, mAR) hesaplayın.

### Temel Kullanım

Tahminlerinizi [COCO result JSON formatına](https://cocodataset.org/#format-results) dönüştürmeniz gerekir. Bu formatı oluşturmak için [`sahi predict`](#predict-command-usage) komutunu kullanın.

```bash
sahi coco evaluate --dataset_json_path dataset.json \
  --result_json_path result.json
```

COCO değerlendirme metriklerini hesaplar ve sonuçları çıktı klasörüne aktarır.

### Parametreler

**Metrik Tipi:**

- `--type bbox` - Bounding box tespitlerini değerlendirir (varsayılan)
- `--type segm` - Instance segmentation maskelerini değerlendirir

**Skorlama Seçenekleri:**

- `--classwise` - Genel metriklerin yanı sıra sınıf bazında skorları hesaplar

**Tespit Limitleri:**

- `--max_detections 100` - Görsel başına maksimum tespiti belirler (varsayılan: `500`)

**IOU Eşikleri:**

- `--iou_thrs 0.5` - IOU eşiğini belirtir (varsayılan: 0.50:0.95 ve 0.5)

**Çıktı:**

- `--out_dir output/folder` - Çıktı dizinini belirtir

**Backend:**

- `--backend ultrafast` - pycocotools yerine [ultrafast-pycocotools](https://github.com/developer0hye/ultrafast-pycocotools) kullanır (kurulum: `pip install "sahi[ultrafast]"`)

---

## `coco analyse` komutunun kullanımı { #coco-analyse-command-usage }

COCO tahminleri için ayrıntılı hata analizi grafikleri oluşturun. Grafikler için matplotlib ve pycocotools gerekir: `pip install "sahi[plot]" pycocotools`.

### Temel Kullanım

Tahminlerinizi [COCO result JSON formatına](https://cocodataset.org/#format-results) dönüştürmeniz gerekir. Bu formatı oluşturmak için [`sahi predict`](#predict-command-usage) komutunu kullanın.

```bash
sahi coco analyse --dataset_json_path dataset.json \
  --result_json_path result.json \
  --out_dir output/directory
```

Kapsamlı hata analizi grafikleri oluşturur ve bunları belirtilen klasöre aktarır.

### Parametreler

**Analiz Tipi:**

- `--type bbox` - Bounding box tespitlerini analiz eder (varsayılan)
- `--type segm` - Instance segmentation maskelerini analiz eder

**Ek Grafikler:**

- `--no_extraplots` - Ek mAP çubuk grafikleri ve annotation alanı istatistikleri oluşturmaz

**Alan Bölgeleri:**

- `--areas "[1024, 9216, 10000000000]"` - Analiz için alan bölgelerini tanımlar (varsayılan: küçük/orta/büyük COCO alanları)

---

## `env` komutunun kullanımı { #env-command-usage }

SAHI ile ilgili yüklü paket sürümlerini görüntüleyin.

### Kullanım

```bash
sahi env
```

### Örnek Çıktı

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

## `version` komutunun kullanımı { #version-command-usage }

Mevcut yüklü SAHI sürümünüzü görüntüleyin.

### Kullanım

```bash
sahi version
```

---

## Özel Komut Dosyaları (Custom Scripts)

Tüm komut dosyaları [scripts dizininden](https://github.com/obss/sahi/tree/main/scripts) indirilebilir ve özel ihtiyaçlarınıza göre değiştirilebilir.

SAHI'yi pip ile kurduktan sonra tüm komut dosyaları herhangi bir dizinden çağrılabilir:

```bash
python script_name.py
```

---

## Ek Kaynaklar

- [Prediction Araçları](predict.md): Prediction parametreleri ve görselleştirme için Python API'si
- [COCO Araçları](coco.md): COCO veri kümesi operasyonları için Python API'si
- [Model Entegrasyonları](guides/models.md): Kütüphaneye özel kurulum kılavuzları
- [Etkileşimli Notebook'lar](notebooks.md): Tüm kütüphaneler için uygulamalı örnekler
