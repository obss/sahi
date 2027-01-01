---
tags:
  - slicing
  - inference
  - small-object-detection
  - conceptual
---

# Sliced Inference Nasıl Çalışır

## Problem: Büyük Görsellerde Küçük Nesneler

Standart object detector'lar, inference yapmadan önce girdi görsellerini sabit bir çözünürlüğe (örn. 640x640) göre yeniden boyutlandırır (resize). Kaynak görseliniz çok daha büyük olduğunda, örneğin bir 4K drone fotoğrafı veya uydu görseli, küçük nesneler sadece birkaç piksellik boyuta düşer ve geleneksel dedektörler tarafından tespit edilemez hale gelir.

<div align="center">
  <img width="700" alt="sliced inference" src="https://raw.githubusercontent.com/obss/sahi/main/resources/sliced_inference.gif">
</div>

## Çözüm: Dilimle, Tespit Et, Birleştir (Slice, Detect, Merge)

SAHI bu sorunu üç adımda çözer:

### 1. Görseli örtüşen (overlapping) dilimlere (slice/tile) ayırma

Girdi görseli daha küçük parçalardan (patch) oluşan bir ızgaraya (grid) bölünür. Her parçanın boyutu dedektörün beklediği boyuta göre ayarlanır (örn. 512x512); böylece her parça içindeki nesneler güvenilir tespit için yeterli piksel detayını korur.

Dilimler arasındaki örtüşen (overlap) bölgeler, dilim sınırında kalan nesnelerin en az bir parçada tamamen görünür olmasını sağlar.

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

Önemli parametreler:

| Parametre | Ne kontrol eder |
| ----------- | ----------------- |
| `slice_height` / `slice_width` | Piksel cinsinden her bir dilimin boyutu |
| `overlap_height_ratio` / `overlap_width_ratio` | Bitişik dilimler arasındaki örtüşme oranı (0.0 veya daha büyük, 1.0'dan küçük) |
| `auto_slice_resolution` | SAHI'nin dilim boyutlarını görsel çözünürlüğüne göre otomatik seçmesini sağlar |

### 2. Dedektörü her dilimde çalıştırma

Her dilim bağımsız olarak object detection modeline iletilir. Dilimler küçük olduğu için, tam görselde çok küçük olan nesneler artık girdinin anlamlı bir bölümünü kaplar ve güvenilir bir şekilde tespit edilebilir.

İsteğe bağlı olarak SAHI, dedektörü modelin giriş boyutuna (`image_size`) küçültülmüş **tam görsel** üzerinde de çalıştırır (`perform_standard_pred=True`, varsayılan). Bu işlem, birden fazla dilime bölünebilecek büyük nesneleri yakalar.

### 3. Prediction'ları tam görsele geri birleştirme

Dilim (slice) seviyesindeki prediction'lar tam görsel koordinatlarına geri haritalanır. Dilimler birbiriyle örtüştüğü (overlap ettiği) için aynı nesne genellikle birden fazla dilimde tespit edilir. SAHI, bu tekrarlanan (duplicate) tespitleri birleştirmek veya bastırmak için bir postprocessing adımı uygular:

- **GreedyNMM** (varsayılan): Her kutuyu (bounding box) onunla örtüşen (overlapping) kutularla birleştirir. Birleşen kutu hepsini kapsar ve en yüksek skoru alır. Çoğu kullanım senaryosu için en iyisidir.
- **NMM**: Non-Maximum Merging. GreedyNMM'e benzer ancak zincirleri de takip eder: A ile B, B ile C örtüşüyorsa üçü tek kutu olur.
- **NMS**: Non-Maximum Suppression. En yüksek skorlu kutuyu tutar ve örtüşen diğer kutuları eler. Kesin, birleştirilmemiş tespitler istediğinizde kullanın. Döndürülmüş kutulu (OBB) modeller her zaman bunu kullanır ve döndürülmüş kutuları karşılaştırır, bu yüzden yan yana ve açılı duran gemiler ayrı kalır. Dilim kenarında kesilen nesnelerin parçaları kalıyorsa `postprocess_match_threshold=0.3` deneyin.
- **LSNMS**: Locality-Sensitive NMS. Deneyseldir, `lsnms` paketini gerektirir ve yalnızca IOU ile çalışır.
- **STITCH**: Bir dilimin bütün olarak gördüğü kutuları tutar, dilim kenarında kesilen kutuları eler. Hiçbir dilimin bütün görmediği nesnelerin parçaları birleştirilir. COCO ve VisDrone testlerimizde GreedyNMM'den daha doğru, maskelerle daha hızlıdır. Bütün kutular birleştirilmez: üst üste görünen park halindeki araçlar ayrı kalır, ancak yarısı bir ağacın arkasında kalan aracın kutusu kısa olabilir. Aşağıdaki örtüşme metriğini kullanmaz.

Birleştirme adımı farklı örtüşme metrikleri kullanabilir:

- **IOS** (Intersection over Smaller): Daha agresif birleştirme; nesne boyutları geniş bir aralıkta değiştiğinde iyidir.
- **IOU** (Intersection over Union): Standart metrik; daha muhafazakardır.

## Sliced Inference Ne Zaman Kullanılmalı?

Sliced Inference en çok şu durumlarda fayda sağlar:

- Görselleriniz modelin girdi çözünürlüğünden belirgin şekilde büyük olduğunda
- **Küçük nesneleri** tespit etmeniz gerektiğinde (uydu görüntülerindeki araçlar, geniş açılı güvenlik kameralarındaki insanlar, yüksek çözünürlüklü denetim fotoğraflarındaki kusurlar)
- Standart tespit nesneleri kaçırdığında veya düşük güven skorları ürettiğinde

Şu durumlarda gerekli olmayabilir:

- Görselleriniz zaten modelin girdi boyutuna yakınsa
- Yalnızca büyük ve belirgin nesnelerle ilgileniyorsanız
- Inference hızı recall (yakalama oranı) değerinden daha önemliyse

## İnce Ayar (Tuning) İpuçları

**Dilim boyutu (Tile size)**: Dedektörün eğitim çözünürlüğü ile eşleştirin. 640x640 boyutunda eğitilmiş YOLO modelleri için 512--640 arası dilimler iyi çalışır.

**Örtüşme oranı (Overlap ratio)**: 0.2 (%20) ile başlayın. Dilim sınırlarında kaçırılan tespitler fark ederseniz 0.3--0.4 seviyesine çıkarın. Daha yüksek örtüşme, daha fazla dilim ve daha yavaş inference demektir.

**Batch boyutu (Batch size)**: GPU'da `get_sliced_prediction` için `batch_size=8` veya daha yüksek bir değer verin, böylece dilimler tek seferde birlikte işlenir. RTX 4000 Ada dizüstü GPU'da YOLO11n ile 320'lik 91 dilime bölünen 1740x3204 boyutunda bir görsel, `batch_size=1` ile 280 ms, `batch_size=16` ile 95 ms sürdü.

**Standart prediction**: İlgilendiğiniz tüm nesnelerin küçük olduğundan emin değilseniz `perform_standard_pred=True` olarak tutun. Tam görsel geçişi, dilimler arasında kalacak büyük nesneleri yakalar. Bu geçişi dilimlerden daha büyük bir boyutta çalıştırmak için `standard_pred_image_size` değerini verin, örneğin 1920. Bu daha fazla küçük nesne bulabilir, ancak daha yavaştır ve çok büyük görsellerde daha fazla bellek ister. `dynamic=True` olmadan dışa aktarılan modeller, dışa aktarıldıkları boyutta çalışır.

**Postprocessing eşiği**: `postprocess_match_threshold` tekrarlanan (duplicate) tespitlerin ne kadar agresif birleştirileceğini kontrol eder. Düşük değerler daha fazla birleştirir; yüksek değerler ayrı kutuları korur. Varsayılan 0.5 değeri çoğu durum için uygundur.

**Thread'ler**: Her thread'e kendi `detection_model` nesnesini verin, çünkü model son tahminlerini içinde tutar. Sürenin çoğu çok sayıda kutuyu birleştirmeye gidiyorsa, normal Python'da birden fazla thread tek thread'den yavaş olabilir. Bu durumda ayrı process'ler kullanın.

**GIL olmadan Python** (deneysel): SAHI, thread'lerin kutuları aynı anda birleştirebildiği free-threaded Python 3.14 ile de çalışır. OpenCV'nin bunun için henüz hazır bir paketi yok, bu yüzden OpenCV'yi kendiniz derlemeniz ve Python'u `PYTHON_GIL=0` ile başlatmanız gerekir.

## Ön ayarlar (Presets) { #presets }

Ön ayar (preset), tek bir amaç için hazır bir ayar kümesidir. Her ayarı tek tek denemeden iyi bir başlangıç noktası verir:

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

detection_model = AutoDetectionModel.from_pretrained("ultralytics", "yolo26n.pt", preset="balanced")
result = get_sliced_prediction("image.jpg", detection_model)

# kendi verdiğiniz değerler önceliklidir, diğerleri ön ayardan gelir
result = get_sliced_prediction("image.jpg", detection_model, batch_size=4)
```

| Ön ayar | Ne yapar | En uygun olduğu durum | Hız\* |
| --- | --- | --- | --- |
| `None` (varsayılan) | Dilim boyutu görsele göre seçilir, dilimler tek tek işlenir, ayrıca tüm görsel, FP32 ile | Mevcut kodlar, hiçbir şey değişmez | 1x |
| `balanced` | 8'li batch'lerle 640'lık dilimler ve 640'a boyutlandırılmış tam görsel | Genel kullanım. Varsayılan ayarlar kadar büyük nesne bulur | 1,7x ile 3,4x arası |
| `fast` | 8'li batch'lerle 640'lık dilimler, tam görsel yok | Video ve uç cihazlar, büyük nesneler daha az önemliyse | 2x ile 7x arası |
| `precise` | Yalnızca 1920'ye boyutlandırılmış tam görsel. 1920'den büyük görsellerde ayrıca 8'li batch'lerle 1920'lik dilimler | Drone, uydu veya kalite kontrol görsellerindeki küçük nesneler, az yanlış tespitle | 1,9x ile 4,5x arası |

Tüm ön ayarlar, NVIDIA GPU'da Ultralytics modellerini FP16 ile çalıştırır. `sahi predict` komutu aynı ön ayarları `--preset` ile alır ve yazdığınız seçenekler önceliklidir. Ön ayarlar, SAHI'nin Ultralytics ile çalıştırdığı YOLO ve RT-DETR gibi modeller için ayarlanmıştır. Diğer modeller yalnızca dilim ve batch ayarlarını alır.

\* Dilimleri tek tek işleyen ön ayarsız `get_sliced_prediction` ile karşılaştırma. Drone görsellerinde, YOLO26 modelleriyle ve NVIDIA GPU'larda ölçülmüştür. Kazanç GPU'ya ve modele göre değişir.

Ön ayarlar 640x640 boyutunda eğitilmiş bir model varsayar. Modeliniz başka bir boyutta eğitildiyse `image_size` değerini de verin. RT-DETR modelleri ve `dynamic=True` olmadan dışa aktarılan modeller `precise` ile birçok nesneyi kaçırabilir. `precise` görseli 1920'ye büyütür. Bu küçük nesnelerde yardımcı olur ama büyük nesneleri bulmayı zorlaştırır, bu yüzden önemsediğiniz nesneler küçükse kullanın.

Kendi ayarlarınızı kullanmak için bir YAML dosyasına yazın ve yolunu verin, `preset="my_preset.yaml"` veya `--preset my_preset.yaml`. Her satır isteğe bağlıdır. Örneğin bu dosya 640'lık dilimler kullanır ve tam görseli ayrıca 1920'de çalıştırır:

```yaml
image_size: 640                # her dilim için model girdi boyutu
half: true                     # FP16, yalnızca Ultralytics modelleri kullanır
slice_height: 640
slice_width: 640
batch_size: 8                  # tek seferde işlenen dilim sayısı
perform_standard_pred: true    # tam görseli de çalıştır
standard_pred_image_size: 1920 # tam görsel için model girdi boyutu
```

## Sonraki Adımlar

- [Hızlı Başlangıç](../quick-start.md): SAHI'yi kullanmaya başlayın
- [Model Entegrasyonları](models.md): SAHI'yi kendi tespit kütüphanenizle kullanın
- [Postprocessing Backend'leri](../postprocess/backends.md): Hız için NMS/NMM backend'ini yapılandırın
