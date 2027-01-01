---
hide:
  - navigation
tags:
  - changelog
  - release-notes
---

# 📝 CHANGELOG



## 🚀 SAHI v0.20.3 Release Notes



A small release that makes the STITCH merge better at long objects.



### ✨ Improved



- **`postprocess_type="STITCH"` joins long objects that go over several slices** ([#1688](https://github.com/obss/sahi/pull/1688)). Before, they stayed in pieces when no slice and no full image prediction saw all of them. With slices of 320 and without the full image, AP goes from 35.0 to 42.0 on COCO and from 19.4 to 19.8 on VisDrone with YOLO26s. With the full image it stays about the same. The default is still `GREEDYNMM`.



### 🙏 Thanks



Thanks to [@onuralpszr](https://github.com/onuralpszr) for the work in this release, and to everyone in [this discussion](https://github.com/obss/sahi/discussions/1675) about thin objects, which led to it.



## 🚀 SAHI v0.20.2 Release Notes



A fix release for COCO datasets, rotated objects, TIFF and AVIF images, with a faster STITCH merge and faster PNG saving.



If you use `export_as_yolo` with `mp=True`, please update. It could overwrite your original images when images in different folders have the same file name.



### 🐛 Fixes



- **The parallel YOLO export no longer overwrites images with the same name** ([#1682](https://github.com/obss/sahi/pull/1682)). It also left out many of their labels.

- **Sliced OBB predictions keep rotated objects that lie side by side** ([#1674](https://github.com/obss/sahi/pull/1674)), such as ships in a harbor.

- **RLE masks are loaded as polygons** ([#1670](https://github.com/obss/sahi/pull/1670)). `Coco` and `slice_coco` used the box instead of the mask before.

- **`merge` keeps the categories of the second dataset** ([#1672](https://github.com/obss/sahi/pull/1672)), and supercategories stay when categories are updated or merged ([#1671](https://github.com/obss/sahi/pull/1671)).

- **Clipping boxes to the image keeps the predictions** ([#1673](https://github.com/obss/sahi/pull/1673)).

- **Loading with `use_threads=True` raises errors and keeps the image order** ([#1683](https://github.com/obss/sahi/pull/1683)). A broken annotation could leave images out without a message.

- **`add_bbox_and_area_to_coco` works with RLE masks and with annotations that only have a box** ([#1684](https://github.com/obss/sahi/pull/1684)). `count_images_with_category` now counts images without annotations in the total, so its frequencies can be lower than before.

- **TIFF images with an alpha band keep their colors** ([#1676](https://github.com/obss/sahi/pull/1676)).

- **Rotated AVIF photos are turned the right way** ([#1679](https://github.com/obss/sahi/pull/1679)), and `read_image` reads rotated TIFF files.

- **Auto slice size works for very thin images** ([#1677](https://github.com/obss/sahi/pull/1677)). It ran forever before.

- **COCO boxes with small number types such as `uint8` keep their size** ([#1678](https://github.com/obss/sahi/pull/1678)).



### ⚡ Performance



- **The STITCH merge is faster with many boxes** ([#1680](https://github.com/obss/sahi/pull/1680)), 21 ms instead of 146 ms for 6,000 boxes.

- **PNG pictures and slices are saved faster** ([#1681](https://github.com/obss/sahi/pull/1681)). `slice_coco` takes 52 ms instead of 75 ms per 4K image in our test. The pixels are the same, and slices are about 15% larger.

- **`split_coco_as_train_val` is about 5 times faster** ([#1685](https://github.com/obss/sahi/pull/1685)). The parts of a dataset named `cars` are now called `cars_train` and `cars_val`.



### 📚 Documentation



- **Tips for threads and Python without the GIL** ([#1686](https://github.com/obss/sahi/pull/1686)) in the sliced inference guide, in English, Turkish and Chinese.



### 🙏 Thanks



Thanks to [@panyapat-wongdee](https://github.com/panyapat-wongdee), [@alialrikabi313](https://github.com/alialrikabi313), [@BigSmoKe07](https://github.com/BigSmoKe07), [@baimocn](https://github.com/baimocn), [@Honorllq](https://github.com/Honorllq) and [@onuralpszr](https://github.com/onuralpszr) for their work in this release.



## 🚀 SAHI v0.20.1 Release Notes



A small release with three fixes for TorchVision checkpoints, HuggingFace class names and LSNMS.



### 🐛 Fixes



- **TorchVision checkpoints saved on a GPU load on a machine without one** ([#1666](https://github.com/obss/sahi/pull/1666)). The weights now go to the device the model runs on.

- **HuggingFace models use the `category_mapping` you pass in** ([#1667](https://github.com/obss/sahi/pull/1667)). It was ignored before. Classes that are not in it keep the name from the model.

- **LSNMS keeps class ids above 255 apart** ([#1668](https://github.com/obss/sahi/pull/1668)), so a box of class 257 is no longer dropped because of class 1. It also accepts an empty list of predictions.



### 🙏 Thanks



Thanks to [@panyapat-wongdee](https://github.com/panyapat-wongdee) and [@onuralpszr](https://github.com/onuralpszr) for their work in this release.



## 🚀 SAHI v0.20.0 Release Notes



A release that adds the STITCH merge for objects cut by a slice border, makes `sahi predict` about twice as fast when it saves pictures and fixes Roboflow Universe models, command line values and box areas.



### ✨ New



- **`postprocess_type="STITCH"` prefers whole boxes over boxes cut by a slice border** ([#1660](https://github.com/obss/sahi/pull/1660), [#1663](https://github.com/obss/sahi/pull/1663)). An object at the border of a slice gets a box that is too small. STITCH drops it when another slice or the full image saw the whole object, and joins the pieces when none did. In our tests AP goes from 49.8 to 53.4 on COCO and from 20.5 to 21.4 on VisDrone with YOLO26m. The default is still `GREEDYNMM`.

- **Roboflow `inference` and `rfdetr` install on Python 3.14** ([#1649](https://github.com/obss/sahi/pull/1649)). The `roboflow` extra now needs `inference` 1.12.0 or newer.



### ⚡ Performance



- **`predict` saves pictures while the next image is predicted** ([#1656](https://github.com/obss/sahi/pull/1656)). Together with the two changes below, a 4K photo takes 61 ms instead of 144 ms with YOLO26n, and 132 ms instead of 291 ms with masks from YOLO11n-seg.

- **Masks are drawn faster** ([#1659](https://github.com/obss/sahi/pull/1659)), because only the area an object covers is filled.

- **Ultralytics masks turn into polygons faster on a GPU** ([#1647](https://github.com/obss/sahi/pull/1647)), 3 to 8 times in our test with 4K images.

- **PNG slices are saved faster** ([#1658](https://github.com/obss/sahi/pull/1658)), 42 ms instead of 55 ms per image in our test. The pixels are the same and the files are a few percent larger.

- **Detectron2 masks are converted once instead of twice** ([#1648](https://github.com/obss/sahi/pull/1648)), 8 ms instead of 27 ms for 100 masks.



### 🐛 Fixes



- **Roboflow Universe models get the right colors** ([#1646](https://github.com/obss/sahi/pull/1646)). Red and blue were swapped, so the results change.

- **Roboflow predictions for several images come back as one list per image** ([#1648](https://github.com/obss/sahi/pull/1648)).

- **Torchvision and RF-DETR skip an empty mask** ([#1648](https://github.com/obss/sahi/pull/1648)) instead of stopping the run.

- **Boxes with small number types such as `uint8` and `uint16` have the right area** ([#1661](https://github.com/obss/sahi/pull/1661)). A 512 x 512 box in `uint16` had an area of 0.

- **`--exclude_classes_by_name person` and `--exclude_classes_by_id 0` work with a single value** ([#1651](https://github.com/obss/sahi/pull/1651)). They were ignored before.

- **Text values on the command line stay as typed** ([#1654](https://github.com/obss/sahi/pull/1654)), so a folder named `2024` or a run named `exp#2` works.

- **The COCO error analysis lets its workers finish** ([#1652](https://github.com/obss/sahi/pull/1652)) before it stops them.



### 📚 Documentation



- **The home page and the Quick Start have a friendlier start** ([#1650](https://github.com/obss/sahi/pull/1650), [#1653](https://github.com/obss/sahi/pull/1653)) with a short example, in English, Turkish and Chinese.

- **The three languages have the same content again** ([#1662](https://github.com/obss/sahi/pull/1662)), with command line options that were not explained before.

- **The `sahi coco` examples use the flags the commands accept** ([#1655](https://github.com/obss/sahi/pull/1655)).



### 🙏 Thanks



Thanks to [@sinanonur](https://github.com/sinanonur), [@hassaanch23](https://github.com/hassaanch23), [@Honorllq](https://github.com/Honorllq) and [@onuralpszr](https://github.com/onuralpszr) for their work in this release.



## 🚀 SAHI v0.19.0 Release Notes



A release that drops shapely, adds presets for sliced prediction, makes COCO loading and slicing faster and fixes COCO categories, polygons, 16-bit images and folder runs.



🎆 **Happy New Year!** Thank you to everyone who used SAHI, reported a problem or sent a fix this year. We wish you a healthy and happy new year, with every small object found. ✨



### ✨ New



- **SAHI no longer needs `shapely`** ([#1642](https://github.com/obss/sahi/pull/1642)). A small built-in polygon module cuts, measures and merges the outlines. SAHI now lists 3 dependencies instead of 4: `opencv-python`, `pillow` and `numpy`.

- **Presets set up sliced prediction with one argument** ([#1612](https://github.com/obss/sahi/pull/1612)). Pass `preset="balanced"`, `"fast"`, `"precise"` or your own YAML file to `AutoDetectionModel.from_pretrained`, or `--preset` to `sahi predict`. Values you pass yourself win. On drone images with YOLO26 models on a GPU, `balanced` is 1.7x to 3.4x faster than the defaults.

- **`get_slice_predictions` returns the predictions of each slice before they are merged** ([#1629](https://github.com/obss/sahi/pull/1629)), so you can see which slice found an object or merge them your own way.

- **The Atto, Femto, Pico, XLarge and 2XLarge RF-DETR models load by name** ([#1636](https://github.com/obss/sahi/pull/1636)). They need `rfdetr[plus]`.



### ⚡ Performance



- **COCO datasets with polygons load and slice faster** ([#1642](https://github.com/obss/sahi/pull/1642)). In our test, loading takes 87 ms instead of 398 ms and slicing 2.2 s instead of 3.7 s. NMS on 100,000 boxes takes 89 ms instead of 168 ms.

- **`update_categories` copies only the annotations it changes** ([#1638](https://github.com/obss/sahi/pull/1638)), 10 ms instead of 104 ms in our test.



### 👀 Worth knowing



- **The shapely helpers are gone** ([#1642](https://github.com/obss/sahi/pull/1642)): `ShapelyAnnotation`, `from_shapely_annotation`, `to_shapely_annotation` and the `sahi.utils.shapely` module. If your code imported `shapely` because SAHI installed it, install it yourself now.

- **A few sliced annotations get a slightly different box** ([#1642](https://github.com/obss/sahi/pull/1642)), only where the outline crosses itself. In our test it was 14 of 42,616.

- **`predict` raises an error when it gets both a loaded model and a preset** ([#1612](https://github.com/obss/sahi/pull/1612)). Give the preset to `from_pretrained` in that case.



### 🐛 Fixes



- **COCO polygons with fewer than 3 points are skipped** ([#1642](https://github.com/obss/sahi/pull/1642)) instead of stopping the run.

- **16-bit grayscale PNG images are turned by their EXIF orientation again** ([#1641](https://github.com/obss/sahi/pull/1641)).

- **`update_categories` gives the right labels after upsampling** ([#1638](https://github.com/obss/sahi/pull/1638)). Images that appear more than once were remapped more than once.

- **Annotations that miss the slice are left out with `min_area_ratio=0`** ([#1639](https://github.com/obss/sahi/pull/1639)). They were exported with an empty box that SAHI could not load again.

- **`remapping_dict` can list only some of the categories** ([#1630](https://github.com/obss/sahi/pull/1630)). The others keep their id.

- **`Coco.stats` is calculated again after adding an image or a category** ([#1631](https://github.com/obss/sahi/pull/1631)).

- **`Coco.merge` leaves the dataset you pass in unchanged** ([#1634](https://github.com/obss/sahi/pull/1634)).

- **YAML comments after quoted and empty values are read correctly** ([#1632](https://github.com/obss/sahi/pull/1632)).

- **`sahi predict` on a folder skips files that only have an image extension inside their name** ([#1633](https://github.com/obss/sahi/pull/1633)), such as `a.tif.aux.xml`.

- **`crop_object_predictions` skips empty crops** ([#1635](https://github.com/obss/sahi/pull/1635)).



### 📚 Documentation



- **The sliced inference guide explains the presets** ([#1612](https://github.com/obss/sahi/pull/1612)) and which one fits which images, in English, Turkish and Chinese.

- **The `slice_coco` examples show the output arguments** ([#1637](https://github.com/obss/sahi/pull/1637)).



### 🙏 Thanks



Thanks to [@panyapat-wongdee](https://github.com/panyapat-wongdee), [@Ishaan3H](https://github.com/Ishaan3H), [@M-Colley](https://github.com/M-Colley), [@alierguney1](https://github.com/alierguney1), [@RajChaudhary01](https://github.com/RajChaudhary01), [@prabaljainn](https://github.com/prabaljainn), [@UmerMustafa00](https://github.com/UmerMustafa00), [@sinanonur](https://github.com/sinanonur) and [@onuralpszr](https://github.com/onuralpszr) for their work in this release.



## 🚀 SAHI v0.18.0 Release Notes



A release that drops three dependencies, picks devices more reliably, runs box merging on the device of the model, closes exported videos as soon as `predict` returns and fixes 16-bit images, FiftyOne, error analysis, COCO exports, export names and YOLOv5 thresholds.



### ✨ New



- **SAHI no longer needs `fire`, `pyyaml` or `tqdm`** ([#1601](https://github.com/obss/sahi/pull/1601), [#1602](https://github.com/obss/sahi/pull/1602), [#1623](https://github.com/obss/sahi/pull/1623)). A small built-in runner reads the command line the same way, built-in helpers read and write the YAML files, and a small built-in progress bar shows how many images or slices are done. SAHI now lists 4 dependencies instead of 7.



### ⚡ Performance



- **Box merging runs on the device of the model** ([#1609](https://github.com/obss/sahi/pull/1609)). A model on `cuda:1` merges on `cuda:1`, and a model on the CPU merges on the CPU without starting CUDA. With a GPU model the speed and the kept boxes stay the same.



### 👀 Worth knowing



- **`select_device` no longer changes `CUDA_VISIBLE_DEVICES`** ([#1603](https://github.com/obss/sahi/pull/1603)). `cuda:N` is the N-th visible GPU, as in PyTorch, so `cuda:1` works on a machine with two GPUs. A device that is not there falls back to the CPU with a warning.

- **Images that differ only in their suffix get their own exports** ([#1606](https://github.com/obss/sahi/pull/1606)). For `a.jpg` and `a.png` in one folder, the second is exported as `a_2` instead of overwriting the first.

- **If your code imported `fire`, `yaml` or `tqdm` because SAHI installed them**, install them yourself now.

- **"Performing prediction on N slices." and "Prediction time is" are printed to stderr** with the progress bar ([#1623](https://github.com/obss/sahi/pull/1623)), so they stay on their own line in a terminal and in notebooks.



### 🐛 Fixes



- **16-bit grayscale images keep their gray levels** ([#1627](https://github.com/obss/sahi/pull/1627)). Pillow clipped them at 255 when converting to RGB, so 16-bit PNG and TIFF files such as thermal or X-ray images came out almost white and the model found nothing. They now read the same as with OpenCV.

- **The FiftyOne integration works with current FiftyOne** ([#1604](https://github.com/obss/sahi/pull/1604)). `sahi coco fiftyone`, `sahi predict-fiftyone` and `create_fiftyone_dataset_from_coco_file` failed while creating the dataset.

- **`sahi coco analyse` works when categories have no supercategory** ([#1605](https://github.com/obss/sahi/pull/1605)).

- **YOLOv5 models use the `confidence_threshold` of each call** ([#1607](https://github.com/obss/sahi/pull/1607)) instead of the one they were created with.

- **`sahi predict` with `--dataset_json_path` no longer crashes on ground truth boxes with zero area** ([#1610](https://github.com/obss/sahi/pull/1610)). They are skipped when drawing, so the predictions of the run are saved.

- **`sahi predict` closes the video writer after the last frame** ([#1620](https://github.com/obss/sahi/pull/1620)), so the exported video is finished as soon as `predict` returns.

- **COCO prediction exports match the dataset export when `ignore_negative_samples` is set** ([#1613](https://github.com/obss/sahi/pull/1613)). Images without labels are skipped in both, so the image ids line up.

- **`update_categories` and merging `Coco` objects keep the predictions** ([#1614](https://github.com/obss/sahi/pull/1614)). Predictions of a category that is not in the new list are dropped.

- **The scikit-image fallback reads gray and RGBA images** ([#1615](https://github.com/obss/sahi/pull/1615)) and returns RGB, as the main reader does.

- **`shift_bboxes` works on an empty batch of boxes** ([#1616](https://github.com/obss/sahi/pull/1616)).

- **Numpy scores become Python floats** ([#1617](https://github.com/obss/sahi/pull/1617)), so the dicts from `to_coco_predictions()` work with `json.dumps`.

- **`increment_path` ignores digits in parent folder names** ([#1618](https://github.com/obss/sahi/pull/1618)), so a run inside `exp2/` is not counted as a previous run.

- **Unknown commands and flags on the command line say which one is wrong** ([#1601](https://github.com/obss/sahi/pull/1601)).



### 📚 Documentation



- **The FiftyOne and CLI pages use the right `--iou_thresh` flag** ([#1608](https://github.com/obss/sahi/pull/1608)), in English, Turkish and Chinese.

- **The postprocess backend page says box merging follows the model device** ([#1609](https://github.com/obss/sahi/pull/1609)).

- **SAHI is REUSE compliant** ([#1625](https://github.com/obss/sahi/pull/1625)). Every file lists its copyright and license, CI checks it, and the README has REUSE and coverage badges.



### 🧪 Tests



- **The test suite is reworked** ([#1619](https://github.com/obss/sahi/pull/1619)). Duplicated tests are merged into tables, CI coverage goes from 79% to 98%, and CI fails when it drops below 97%.

- **The contributing guide links to the test guide** ([#1624](https://github.com/obss/sahi/pull/1624)), so a new test starts as a row in an existing table.



### 🙏 Thanks



Thanks to [@panyapat-wongdee](https://github.com/panyapat-wongdee), [@gvdnikhil](https://github.com/gvdnikhil), [@Ishaan3H](https://github.com/Ishaan3H), [@loka0001](https://github.com/loka0001), [@alierguney1](https://github.com/alierguney1), [@DaniilPak](https://github.com/DaniilPak) and [@onuralpszr](https://github.com/onuralpszr) for their work in this release.



## 🚀 SAHI v0.17.0 Release Notes



A release that makes folder runs faster, lets the full image step run at a larger size and fixes box checks, mask holes, segm evaluation and a few model edge cases.



### ✨ New



- **The full image step can run at a larger size than the slices** ([#1597](https://github.com/obss/sahi/pull/1597)). Pass `standard_pred_image_size`, for example 1920, to `get_sliced_prediction`. On VisDrone test-dev with yolo26n, AP goes from 6.1 to 7.6.



### ⚡ Performance



- **Folder runs read the next image while the current one is predicted** ([#1596](https://github.com/obss/sahi/pull/1596)). On 24 images of 24 MP with yolo11n on a GPU, `predict` takes 123 ms per image instead of 175 ms, about 30% faster, with the same predictions.

- **Box checks are faster** ([#1595](https://github.com/obss/sahi/pull/1595)). Creating a prediction takes about 9% less time.



### 👀 Worth knowing



- **Boxes with inverted, negative, NaN or infinite coordinates raise an error** ([#1595](https://github.com/obss/sahi/pull/1595)) instead of giving wrong areas later.

- **An unknown `match_metric` raises an error instead of quietly using IOS** ([#1589](https://github.com/obss/sahi/pull/1589)), and lower case names like `"iou"` work.

- **Every model reads `image_size` at each prediction** ([#1597](https://github.com/obss/sahi/pull/1597)), so changing it after loading works. A Hugging Face model passed in as an object now uses `image_size` too.



### 🐛 Fixes



- **Mask holes are kept when masks are merged and exported** ([#1592](https://github.com/obss/sahi/pull/1592)).

- **Segm evaluation puts each mask in its size group by mask area** ([#1591](https://github.com/obss/sahi/pull/1591)) instead of box area.

- **Local RF-DETR models load without a `category_mapping`** ([#1590](https://github.com/obss/sahi/pull/1590)) and keep rfdetr's class names.

- **The last prediction gets its reading order index in `agg_prediction`** ([#1593](https://github.com/obss/sahi/pull/1593)).

- **`torch_to_numpy` no longer changes the input tensor and works for uint8 images** ([#1594](https://github.com/obss/sahi/pull/1594)).

- **Expanded boxes stay inside the image** ([#1595](https://github.com/obss/sahi/pull/1595)).



### 📚 Documentation



- **The sliced inference guide says the full image is resized to `image_size`** ([#1597](https://github.com/obss/sahi/pull/1597)), in English, Turkish and Chinese.



### 🙏 Thanks



Thanks to [@baimocn](https://github.com/baimocn), [@panyapat-wongdee](https://github.com/panyapat-wongdee), [@anganger](https://github.com/anganger), [@Zephyr4772](https://github.com/Zephyr4772), [@Egbertjing](https://github.com/Egbertjing), [@sinanonur](https://github.com/sinanonur), [@MohammadHijjawi97](https://github.com/MohammadHijjawi97) and [@onuralpszr](https://github.com/onuralpszr) for their work in this release.



## 🚀 SAHI v0.16.0 Release Notes



A release that adds SAM 3 with text prompts, reads videos faster and fixes boxes that were lost or merged differently in postprocessing and in Hugging Face models.



### ✨ New



- **SAM 3 support** ([#1580](https://github.com/obss/sahi/pull/1580)). Set `model_type="sam3"` and SAHI segments every object that matches the names in `category_mapping`. The model guide also shows how to get SAM or SAM 2 masks for boxes found with SAHI.



### ⚡ Performance



- **Videos are read in order instead of seeking before every frame** ([#1576](https://github.com/obss/sahi/pull/1576)), about 5 to 7 times faster on a 10 second 1080p clip with the same frames.

- **COCO polygons need much less memory to become masks** ([#1579](https://github.com/obss/sahi/pull/1579)), with the same pixels.



### 👀 Worth knowing



- **DETR, YOLOS and Table Transformer models can return more detections** ([#1570](https://github.com/obss/sahi/pull/1570)). Detections above the confidence threshold are kept when the no-object class scores higher, as in Hugging Face.

- **NMM merges overlapping boxes with equal scores** ([#1572](https://github.com/obss/sahi/pull/1572)). Before, both came back as separate predictions.

- **NMS with the IOU metric keeps the same boxes on a GPU machine as on a CPU** ([#1573](https://github.com/obss/sahi/pull/1573)).

- **A negative slice size raises an error instead of running forever** ([#1583](https://github.com/obss/sahi/pull/1583)).



### 🐛 Fixes



- **Greedy NMM merges every box it matched** ([#1578](https://github.com/obss/sahi/pull/1578)), so merged boxes and masks are no longer too small.

- **Greedy NMM keeps boxes with no area at a match threshold of zero** ([#1569](https://github.com/obss/sahi/pull/1569)).

- **`image_size` works for all Hugging Face detection models on transformers 5** ([#1582](https://github.com/obss/sahi/pull/1582)), and D-FINE gets the square input it needs.

- **RF-DETR predictions get their names from a `category_mapping` with string keys** ([#1577](https://github.com/obss/sahi/pull/1577)).

- **Clipping COCO boxes to the image no longer fails on annotations that end up empty** ([#1571](https://github.com/obss/sahi/pull/1571)).



### 📚 Documentation



- **The SAM 3 docs are also in Turkish and Chinese** ([#1585](https://github.com/obss/sahi/pull/1585)).

- **The sliced inference guide has a batch size tip** ([#1574](https://github.com/obss/sahi/pull/1574)).



### 🧹 Maintenance



- **Repeated slow tests are removed** ([#1581](https://github.com/obss/sahi/pull/1581)) and the CLI checks run in parallel ([#1567](https://github.com/obss/sahi/pull/1567)).



### 🙏 Thanks



Thanks to [@panyapat-wongdee](https://github.com/panyapat-wongdee), [@codemaster844](https://github.com/codemaster844), [@MohammadHijjawi97](https://github.com/MohammadHijjawi97), [@M-Colley](https://github.com/M-Colley), [@Zetianuser](https://github.com/Zetianuser), [@krishna-bairagi](https://github.com/krishna-bairagi), [@Niyam-Paneru](https://github.com/Niyam-Paneru), [@Zephyr4772](https://github.com/Zephyr4772) and [@baimocn](https://github.com/baimocn) for their work in this release.



## 🚀 SAHI v0.15.0 Release Notes



A release that makes sliced inference faster, adds FP16 and compile options for Ultralytics models, removes three dependencies from the core install and fixes many bugs in COCO, YOLO export, slicing and Hugging Face models.



### ⚡ Performance



- **FP16 and compile options for Ultralytics models** ([#1539](https://github.com/obss/sahi/pull/1539)). With `half=True` and `compile=True` on an NVIDIA GPU, detection slices are cut on the GPU and run in batches, about 3 times faster than 0.14.2 on a 48 MP image with the same detections.

- **Faster sliced inference by default** ([#1532](https://github.com/obss/sahi/pull/1532)), about 1.6 times faster than 0.14.2 with the same results.

- **Greedy NMM and IOS NMS run on numba for small inputs when the automatic backend picks torchvision** ([#1549](https://github.com/obss/sahi/pull/1549)). Together with [#1532](https://github.com/obss/sahi/pull/1532), the default merge step is up to 11 times faster than 0.14.2 on a GPU machine.

- **Mask shifting is vectorized** ([#1547](https://github.com/obss/sahi/pull/1547)), up to 10 times faster, and works on tiles with no masks.

- **`predict` reads each image once as an array** ([#1559](https://github.com/obss/sahi/pull/1559)), which lowers peak memory by about 300 to 400 MB on a 48 MP image.

- **`slice_coco` skips writing tiles it leaves out with `ignore_negative_samples`** ([#1548](https://github.com/obss/sahi/pull/1548)).



### 👀 Worth knowing



- **`click`, `requests` and `matplotlib` are no longer installed with SAHI** ([#1557](https://github.com/obss/sahi/pull/1557)). Only `sahi coco analyse` needs matplotlib: install it with `pip install "sahi[plot]"`. `sahi[all]` includes it.

- **Pillow 10.0 or newer is required** ([#1561](https://github.com/obss/sahi/pull/1561)). Older versions already failed when reading images.

- **D-FINE, RF-DETR, DAB-DETR, LW-DETR, DEIMv2 and PP-DocLayout models use sigmoid scores** ([#1550](https://github.com/obss/sahi/pull/1550)), as in Hugging Face. They now return the same boxes as Hugging Face post-processing instead of many extra low quality ones.

- **`get_sliced_prediction` rejects an unknown `postprocess_type` and overlap ratios that are negative or 1.0 and above before slicing** ([#1555](https://github.com/obss/sahi/pull/1555)).

- **`category_remapping` raises a clear error when a predicted id has no key** ([#1554](https://github.com/obss/sahi/pull/1554)).



### 🐛 Fixes



- **YOLO export uses the names of the data yaml for both splits** ([#1551](https://github.com/obss/sahi/pull/1551)), so val labels point at the right classes.

- **Images with the same stem get their own YOLO label file** ([#1552](https://github.com/obss/sahi/pull/1552)).

- **CocoVid instance ids stay unique across videos and the same on every read** ([#1553](https://github.com/obss/sahi/pull/1553)).

- **Split and copied Coco objects keep their export settings** ([#1544](https://github.com/obss/sahi/pull/1544)).

- **COCO split statistics keep classes with no instances and report finite minima** ([#1546](https://github.com/obss/sahi/pull/1546)).

- **Clipping COCO boxes to the image keeps sub-pixel coordinates** ([#1543](https://github.com/obss/sahi/pull/1543)).

- **COCO dicts merge when the first one has no annotations** ([#1538](https://github.com/obss/sahi/pull/1538)).

- **Expanding a bounding box keeps its tile offset** ([#1556](https://github.com/obss/sahi/pull/1556)).

- **Mask predictions one pixel wide or tall are kept** ([#1531](https://github.com/obss/sahi/pull/1531)), and one-row and one-column masks stay 2D ([#1545](https://github.com/obss/sahi/pull/1545)).

- **`predict` names its exports by the image path relative to the source folder** ([#1533](https://github.com/obss/sahi/pull/1533)), so images no longer overwrite each other.

- **`list_files_recursively` keeps the whole relative path when the folder name repeats** ([#1541](https://github.com/obss/sahi/pull/1541)).

- **The scikit-image fallback in `read_large_image` works again** ([#1540](https://github.com/obss/sahi/pull/1540)).

- **CMYK images and images rotated only in XMP read the same as with Pillow** ([#1560](https://github.com/obss/sahi/pull/1560)).



### 📚 Documentation



- **Docs that contradicted the code are fixed** ([#1554](https://github.com/obss/sahi/pull/1554)): `category_remapping` keys, auto slice factor ranges and prediction return types.

- **The README has a clearer layout and a quick start example** ([#1537](https://github.com/obss/sahi/pull/1537)).



### 🧹 Maintenance



- **CI runs the tests on OpenCV 4 as well as OpenCV 5** ([#1558](https://github.com/obss/sahi/pull/1558)) and its slowest job takes about half the time it did ([#1562](https://github.com/obss/sahi/pull/1562)).

- **Type checking moved from mypy to ty** ([#1536](https://github.com/obss/sahi/pull/1536)) and the git hooks run with prek ([#1535](https://github.com/obss/sahi/pull/1535)).



### 🙏 Thanks



Thanks to [@panyapat-wongdee](https://github.com/panyapat-wongdee), [@lehuuchinh](https://github.com/lehuuchinh), [@prabaljainn](https://github.com/prabaljainn), [@hunterinvariants](https://github.com/hunterinvariants), [@MohammadHijjawi97](https://github.com/MohammadHijjawi97), [@RajChaudhary01](https://github.com/RajChaudhary01), [@Niyam-Paneru](https://github.com/Niyam-Paneru), [@sohailshk](https://github.com/sohailshk), [@Chorispora](https://github.com/Chorispora), [@mh-masum6875](https://github.com/mh-masum6875) and [@fcakyon](https://github.com/fcakyon) for their work in this release.



## 🚀 SAHI v0.14.2 Release Notes



A patch release that fixes NMM dropping boxes, polygon and mask conversion, and the category order in the COCO evaluation and error analysis scripts.



### 🐛 Fixes



- **NMM merges boxes that only match through another box** ([#1524](https://github.com/obss/sahi/pull/1524)) instead of dropping them. Greedy NMM results do not change.

- **COCO segmentations keep sub-pixel polygon coordinates** ([#1525](https://github.com/obss/sahi/pull/1525)), so polygons agree with their boxes after slicing.

- **Mask polygons follow the pixel edges** ([#1526](https://github.com/obss/sahi/pull/1526)), and COCO polygons are turned back into masks the way pycocotools does it.

- **Classwise AP is matched to categories by sorted id** ([#1527](https://github.com/obss/sahi/pull/1527)), so the order of categories in the dataset file no longer shifts the results.

- **COCO error analysis indexes precision by category position, not id** ([#1528](https://github.com/obss/sahi/pull/1528)), so category ids that are not 0, 1, 2 and so on give the right plots.



### 🧹 Maintenance



- **`get_subsampled_coco` and `get_upsampled_coco` share one category check** ([#1529](https://github.com/obss/sahi/pull/1529)) with the same results.



## 🚀 SAHI v0.14.1 Release Notes



A patch release that fixes bugs in COCO loading and export, image reading, torchvision and Ultralytics masks, video input and Windows paths, and makes `create_coco_dict` faster.



### 🐛 Fixes



- **Boxes that fall outside the image keep the right way round** ([#1507](https://github.com/obss/sahi/pull/1507)) when they are clamped to the image.

- **Clipping COCO annotations to the image keeps polygons** ([#1509](https://github.com/obss/sahi/pull/1509)) instead of turning them into boxes.

- **Remapping category ids leaves the given COCO dict unchanged** ([#1514](https://github.com/obss/sahi/pull/1514)), so it can be loaded again.

- **`Coco.from_coco_dict_or_path` with `use_threads=True` loads every image** ([#1511](https://github.com/obss/sahi/pull/1511)) and waits for its own threads only.

- **The COCO evaluation scripts read files as UTF-8** ([#1510](https://github.com/obss/sahi/pull/1510)).

- **YOLO export writes class ids that match the names in the data yaml** ([#1518](https://github.com/obss/sahi/pull/1518)). Class ids are now the position of each category in `names`, so COCO files with ids that do not start at 0 export correctly.

- **YOLO export copies images when symlinks cannot be created** ([#1519](https://github.com/obss/sahi/pull/1519)), as on most Windows accounts.

- **Opened images and arrays in other modes are converted to RGB** ([#1513](https://github.com/obss/sahi/pull/1513)), the same way image paths are.

- **`image_size` is the longer side of the torchvision model input** ([#1515](https://github.com/obss/sahi/pull/1515)). Non-square images were resized smaller than asked, so you may see more detections at the same `image_size`.

- **Ultralytics masks line up with their boxes** ([#1516](https://github.com/obss/sahi/pull/1516)) by cutting the letterbox padding off before resizing.

- **`.wmv` files and upper-case video file names are read as videos in `predict`** ([#1517](https://github.com/obss/sahi/pull/1517)).

- **`increment_path` gives each run its own folder when the name has dots or brackets** ([#1512](https://github.com/obss/sahi/pull/1512)).

- **Images are read and written at non-ASCII paths on Windows** ([#1520](https://github.com/obss/sahi/pull/1520)).



### ⚡ Performance



- **`create_coco_dict` computes the bboxes of all annotations in one batch** ([#1506](https://github.com/obss/sahi/pull/1506)) with the same output as before.



### 📚 Documentation



- **The Chinese site configuration matches the English one** ([#1521](https://github.com/obss/sahi/pull/1521)).



## 🚀 SAHI v0.14.0 Release Notes



A minor release that moves the tests, docs and examples to YOLO26, defaults YOLOE to YOLOE-26, fixes bugs in the YOLOE, YOLO-World, torchvision, Hugging Face and mmdet wrappers, downloads and scripts, and makes COCO slicing and mask drawing faster with the same output.



### 💥 Breaking Changes



- **YOLOE loads `yoloe-26s-seg.pt` when no `model_path` is given** ([#1499](https://github.com/obss/sahi/pull/1499)) instead of `yoloe-11s-seg.pt`. Pass `model_path` to keep using YOLOE-11.

- **The `hugging_face_universal_segmentation` model type is removed** ([#1498](https://github.com/obss/sahi/pull/1498)). It had no module behind it and always failed with `ModuleNotFoundError`. Use `huggingface_segmentation` for those models.



### 🐛 Fixes



- **YOLOE and YOLO-World predictions use the class names set with `set_classes`** ([#1499](https://github.com/obss/sahi/pull/1499)) instead of `'0'`, `'1'` and so on. A `category_mapping` you pass in is still kept.

- **`model_type="yolo-world"` loads** ([#1498](https://github.com/obss/sahi/pull/1498)). The registered class name was misspelled, so it always failed with `AttributeError`.

- **The torchvision wrapper keeps every image of a batch** ([#1502](https://github.com/obss/sahi/pull/1502)) with its own shift amount and full shape, instead of only the last image.

- **Hugging Face panoptic segmentation keeps batch outputs paired with their slices** ([#1502](https://github.com/obss/sahi/pull/1502)). An image with no segments was dropped, so the predictions after it got the wrong slice positions.

- **mmdet inference no longer has a path that raises `NameError`** ([#1502](https://github.com/obss/sahi/pull/1502)).

- **`python -m sahi.scripts.slice_coco` runs** ([#1501](https://github.com/obss/sahi/pull/1501)). It passed the builtin `slice` to Fire instead of `slicer`.

- **`predict` adds up the export time of every image** ([#1501](https://github.com/obss/sahi/pull/1501)) instead of keeping only the last one, and no longer raises `KeyError` with `verbose=2` when there are no images.

- **`predict_fiftyone` counts the prediction time of sliced predictions** ([#1501](https://github.com/obss/sahi/pull/1501)).

- **`sahi env` shows pillow and every installed OpenCV distribution** ([#1501](https://github.com/obss/sahi/pull/1501)), and no longer lists tensorflow, which sahi does not use.

- **Downloads write to a temporary file first** ([#1495](https://github.com/obss/sahi/pull/1495), [#1504](https://github.com/obss/sahi/pull/1504)), so an interrupted download never leaves a broken model file that later runs would load. The YOLOv5 helpers used by the YOLOv5 notebook now go through the same download code.



### ⚡ Performance



All of these give the same output as before ([#1503](https://github.com/obss/sahi/pull/1503)).



| Benchmark | v0.13.1 | v0.14.0 |

| --- | --- | --- |

| `slice_coco` on 50 VisDrone images, 6493 sliced annotations | 1.48 s | 0.92 s |

| Drawing 80 masks on a 4K image | 2.09 s | 0.15 s |

| Drawing masks on 100 frames of the OpenCV `vtest.avi` video | 1.20 s | 0.12 s |



- **Slicing computes each annotation's bbox and area once per image** instead of once per slice.

- **Mask drawing blends only the area each mask covers** instead of the whole image.

- **Sliced prediction and `SliceImageResult` indexing no longer rebuild the slice lists on every access**, and `predict` converts each image to an array once for all exports.



### 🧹 Maintenance & CI



- **Tests and CI commands use YOLO26** ([#1496](https://github.com/obss/sahi/pull/1496)) for detection, segmentation, OBB and ONNX export.

- **CI installs CPU torch** ([#1494](https://github.com/obss/sahi/pull/1494)), which makes the CI caches about three times smaller.

- **`from __future__ import annotations` is removed** ([#1500](https://github.com/obss/sahi/pull/1500)) now that Python 3.10 is the minimum, and ruff stops it from coming back.



### 📚 Documentation



- **The README, docs and examples use YOLO26** ([#1497](https://github.com/obss/sahi/pull/1497)) in English, Turkish and Chinese, and the Ultralytics notebook runs on CPU by default.

- **The YOLOE docs and notebook use YOLOE-26** ([#1499](https://github.com/obss/sahi/pull/1499)) and explain that only the `-pf` models detect objects without prompts.



## 🚀 SAHI v0.13.1 Release Notes



A patch release that adds Python 3.15 support.



### 📦 Build



- **Python 3.15 is supported and tested in CI** ([#1492](https://github.com/obss/sahi/pull/1492)). Core sahi installs and runs on 3.15. torch 2.15.0 and torchvision 0.29.2 are the first releases with Python 3.15 wheels, so installing the `torch` or `torchvision` extra on 3.15 picks those versions or newer.

- **The `onnx` extra skips onnxruntime on Python 3.15** ([#1492](https://github.com/obss/sahi/pull/1492)) until onnxruntime ships wheels for it.



## 🚀 SAHI v0.13.0 Release Notes



A minor release that drops Python 3.8 and 3.9, raises the torch floor to 2.13.0 on every supported Python, and fixes seven bugs in slicing, COCO handling, shapely annotations and image normalization.



### 💥 Breaking Changes



- **Python 3.10 or newer is required** ([#1485](https://github.com/obss/sahi/pull/1485)). Python 3.8 and 3.9 are end of life and torch no longer ships wheels for them. Older Python versions keep installing sahi 0.12.8.

- **The `torch` extra needs torch 2.13.0 or newer and the `torchvision` extra needs torchvision 0.28.0 or newer** ([#1485](https://github.com/obss/sahi/pull/1485), [#1488](https://github.com/obss/sahi/pull/1488)), which clears the torch security alerts that came from the old Python 3.8 and 3.9 pins.



### 🐛 Fixes



- **`shift_masks` moves the mask pixels to their place in the full image** ([#1471](https://github.com/obss/sahi/pull/1471)). It read each row of a boolean mask as a polygon, so the shifted masks were wrong.

- **COCO annotations keep their `iscrowd` flag** ([#1472](https://github.com/obss/sahi/pull/1472)) when loaded, clipped and exported, instead of always being written as 0.

- **Slicing skips zero-area annotations** ([#1473](https://github.com/obss/sahi/pull/1473)) instead of stopping with `ZeroDivisionError`.

- **`get_subsampled_coco` filters category 0** ([#1479](https://github.com/obss/sahi/pull/1479)). `category_id=0` was treated as no category, so every category was subsampled.

- **YOLO export only replaces the image suffix in label paths** ([#1480](https://github.com/obss/sahi/pull/1480)), so folders or file names that contain the suffix, such as `export.jpg/` or `photo.jpg.backup.jpg`, keep their names.

- **Simplifying and buffering annotations made of several polygons works** ([#1481](https://github.com/obss/sahi/pull/1481)) instead of raising `ValueError`.

- **`normalize_numpy_image` returns zeros for an all-black image** ([#1482](https://github.com/obss/sahi/pull/1482)) instead of NaN.

- **Buffering annotations no longer warns about a deprecated shapely argument** ([#1489](https://github.com/obss/sahi/pull/1489)).



### 🧹 Maintenance & CI



- **CI keeps testing the oldest supported torch and torchvision** ([#1491](https://github.com/obss/sahi/pull/1491)). Dependabot no longer bumps their CI pins, which move only when the floor is raised.

- **CI tests Python 3.10 to 3.14** ([#1485](https://github.com/obss/sahi/pull/1485)).



### 📚 Documentation



- **The test guide matches the current test suite and CI** ([#1488](https://github.com/obss/sahi/pull/1488)), and the contributing guide recommends Python 3.12 for development in every language.



## 🚀 SAHI v0.12.8 Release Notes



A patch release that adds LibreYOLO as a detection backend, fixes seven bugs in COCO category remapping, slicing, mask conversion and box merging, and builds boolean masks faster.



### ✨ Features



- **LibreYOLO detection backend** ([#1425](https://github.com/obss/sahi/pull/1425)). Install it with `pip install libreyolo` and load MIT-licensed LibreYOLO models with `model_type="libreyolo"`. It reuses the Ultralytics wrapper, and the models guide covers it in every language ([#1467](https://github.com/obss/sahi/pull/1467)).



### 🐛 Fixes



- **Sliced annotations that touch the slice border are kept** ([#1462](https://github.com/obss/sahi/pull/1462)). When a polygon edge lay exactly on a slice border, the intersection came back as a mix of polygons and lines and the annotation was dropped with area 0. The polygon parts are now kept.

- **NMM merges boxes whose overlap equals the match threshold** ([#1464](https://github.com/obss/sahi/pull/1464)). These boxes were claimed by the keeper but never merged, so they disappeared from the output and the keeper box did not grow.

- **`get_bool_mask_from_coco_segmentation` returns a boolean array** ([#1463](https://github.com/obss/sahi/pull/1463)). It returned the float64 canvas, so `Mask.bool_mask` could not be used to index an image.

- **Category remapping maps each id once** ([#1465](https://github.com/obss/sahi/pull/1465)). With `remapping_dict={0: 1, 1: 2}` both categories ended up with id 2 and loading failed with `KeyError`.

- **Subsampled, upsampled, area filtered and bbox clipped Coco objects keep their categories** ([#1466](https://github.com/obss/sahi/pull/1466)). They applied `remapping_dict` a second time to ids that were already remapped, which also affected `clip_bboxes_to_img_dims=True`.

- **Class-aware NMM and greedy NMM accept an image with no detections** ([#1470](https://github.com/obss/sahi/pull/1470)) instead of raising `AttributeError`.

- **`fix_shift_amount_list` and `fix_full_shape_list` accept empty lists** ([#1459](https://github.com/obss/sahi/pull/1459)) instead of raising `IndexError`.



### ⚡ Performance



- **Boolean masks from COCO polygons build about 8x faster** ([#1463](https://github.com/obss/sahi/pull/1463)). The mask is drawn on a uint8 canvas instead of float64, which takes a 1080p mask from 1.03 ms to 0.13 ms on an Intel Core i7-13850HX and uses 8x less memory.



### 📚 Documentation



- **The Chinese and Turkish docs match the English docs again** ([#1461](https://github.com/obss/sahi/pull/1461)).

- **The RT-DETR guide uses the Ultralytics weights the backend loads** ([#1467](https://github.com/obss/sahi/pull/1467)), and the `coco slice` CLI docs no longer list a `--backend` option it does not have ([#1460](https://github.com/obss/sahi/pull/1460)).



## 🚀 SAHI v0.12.7 Release Notes



A patch release that adds an optional ultrafast-pycocotools backend to COCO evaluation, fixes four crashes and miscounts in COCO and video utilities, speeds up postprocessing and sliced prediction, and raises the torch floor to 2.13.0 on Python 3.10 and newer.



### ✨ Features



- **`sahi coco evaluate` can run on ultrafast-pycocotools** ([#1452](https://github.com/obss/sahi/pull/1452)). Install it with `pip install "sahi[ultrafast]"` and pass `--backend ultrafast` on the CLI or `backend="ultrafast"` to `sahi.scripts.coco_evaluation.evaluate`. pycocotools stays the default, and the tests check that both backends return the same bbox and segm results ([#1457](https://github.com/obss/sahi/pull/1457)).



### 🐛 Fixes



- **COCO evaluation accepts a list of IoU thresholds** ([#1452](https://github.com/obss/sahi/pull/1452)). Passing `iou_thrs` as a list stopped in the summary step with a NumPy "nonzero on 0d arrays" error. Thresholds are now always stored as an array.

- **Video prediction counts skipped frames correctly** ([#1449](https://github.com/obss/sahi/pull/1449)). The progress bar total only accounted for `frame_skip_interval` while a visual was shown, and the exported video used `fps / frame_skip_interval` instead of `fps / (frame_skip_interval + 1)`, so it played back faster than the source.

- **`remove_invalid_coco_results` skips bboxes that do not have four values** ([#1455](https://github.com/obss/sahi/pull/1455)) instead of raising `IndexError`.

- **`get_coco_segmentation_from_obb_points` returns an empty list for empty input** ([#1456](https://github.com/obss/sahi/pull/1456)) instead of raising `IndexError`.



### ⚡ Performance



- **NMS and greedy NMM choose the stored-pair path again when boxes are spread out** ([#1443](https://github.com/obss/sahi/pull/1443)). Since `0.12.5` they always read rows from the STRtree on demand, which is slower than a stored pair list when boxes are spread out. They now pick the path by crowding the same way NMM does, and the output is unchanged.

- **Streaming postprocessing drops boxes it has finished with** ([#1426](https://github.com/obss/sahi/pull/1426)). Settled boxes are removed from later STRtree queries, so crowded inputs query a tree that shrinks as the loop runs.

- **Sliced prediction decodes the source image once** ([#1445](https://github.com/obss/sahi/pull/1445)). `get_sliced_prediction` used to decode the file four times. It now reuses the decode that slicing already holds.

- **`slice_image` uses less peak memory** ([#1421](https://github.com/obss/sahi/pull/1421)). Local files decode straight to a NumPy array with OpenCV instead of going through Pillow, and `read_image_size` reads the size from the file header without decoding the image. 16-bit files and anything else OpenCV declines use the Pillow path as before.



### 📦 Build



- **The torch floor is 2.13.0 on Python 3.10 and newer** ([#1440](https://github.com/obss/sahi/pull/1440)), 2.8.0 on Python 3.9 and 2.4.1 on Python 3.8, the newest release each of them still has wheels for.

- **Development installs pick the torch build that matches the machine** ([#1446](https://github.com/obss/sahi/pull/1446)), CUDA or CPU, instead of always CPU.

- **CI tests Python 3.13 and 3.14** ([#1433](https://github.com/obss/sahi/pull/1433)).



### 📚 Documentation



- **Documented commands, defaults and examples match the code** ([#1427](https://github.com/obss/sahi/pull/1427), [#1452](https://github.com/obss/sahi/pull/1452)). This includes the `coco evaluate` options, which now list `--type segm`, `--max_detections` and `--backend`.

- **The quick start ends in a prediction, pages link to the next page, and API parameters are shown as tables** ([#1428](https://github.com/obss/sahi/pull/1428), [#1429](https://github.com/obss/sahi/pull/1429)).

- **The docs point at the site they are published on and serve their markdown** ([#1431](https://github.com/obss/sahi/pull/1431)), and demo links resolve outside GitHub ([#1435](https://github.com/obss/sahi/pull/1435)).

- **A new notebook measures batched sliced inference speed** ([#1447](https://github.com/obss/sahi/pull/1447)) on the machine it runs on and checks that batching does not change the detections.

- **The README install example uses torch 2.13.0 on CUDA 13.0.**

- **General cleanups** ([#1430](https://github.com/obss/sahi/pull/1430), [#1436](https://github.com/obss/sahi/pull/1436), [#1441](https://github.com/obss/sahi/pull/1441), [#1442](https://github.com/obss/sahi/pull/1442), [#1444](https://github.com/obss/sahi/pull/1444)): notebook outputs are stripped, autoref warnings and dead links are fixed, and punctuation is consistent.



## 🚀 SAHI v0.12.6 Release Notes



A patch release with one performance fix. NMM postprocessing no longer slows down as its merge groups grow, which is the shape crowded scenes produce.



### ⚡ Performance



- **NMM stops rescanning merge lists it has already filled** ([#1422](https://github.com/obss/sahi/pull/1422)). Every candidate box was first searched for in the Python list of boxes already merged into the current keeper, and only then checked against the `merge_to_keep` array. That search costs one step per box already in the group, so a crowded scene, which ends up with a few very large groups, paid it on almost every candidate. A box is appended to a merge list and recorded in `merge_to_keep` in the same step, so the array lookup on its own already answers the question and the list search only repeated it. Removing it leaves every group exactly as it was and turns the merge bookkeeping from quadratic in the size of a group into linear. The dense, stored-pair and streaming paths share this bookkeeping, so all three improve, and the numba backend inherits the change through the dense one.



![NMM merge time before and after, on crowded scenes](https://raw.githubusercontent.com/obss/sahi/main/resources/nmm-crowded-speedup.png)



NMM on a crowded layout, `IOS / 0.3`:



| boxes | before | after | speedup |

| ----: | -----: | ----: | ------: |

| 2000 | 324 ms | 199 ms | 1.6x |

| 5000 | 2132 ms | 896 ms | 2.4x |

| 10000 | 13303 ms | 3531 ms | 3.8x |

| 20000 | 80153 ms | 14625 ms | 5.5x |

| 33337 | 297170 ms | 48926 ms | 6.1x |



### 📚 Documentation



- **The Chinese documentation now covers `0.12.5`** ([#1423](https://github.com/obss/sahi/pull/1423)).



## 🚀 SAHI v0.12.5 Release Notes



A patch release that finishes the postprocessing memory work started in `0.12.2`, which turned out to help only when boxes were spread out, and fixes two correctness problems found while testing it.



### 🐛 Fixes



- **Postprocessing memory no longer depends on how crowded the boxes are** ([#1417](https://github.com/obss/sahi/pull/1417)). Avoiding the `N x N` overlap matrix by storing one entry per intersecting pair is only a saving while boxes are spread out. Boxes piled on top of each other intersect nearly everything, so the pair count approaches `N^2` and the stored list costs about as much as the matrix it replaced, which is exactly the layout that sliced inference produces on crowd scenes and small-object imagery. The merge loops read one row of matches at a time, and NMS and greedy NMM only ever read rows of boxes that survived, so rows are now answered from the STRtree on demand and peak memory is bounded by `O(N + max_degree)` whatever the layout. NMM reads a row per box rather than per survivor, so it keeps the stored pair list until that list is projected to be large.

- **A non-positive `match_threshold` no longer builds a metric matrix** ([#1417](https://github.com/obss/sahi/pull/1417)). Both metrics are non-negative, so `metric >= 0` holds for every pair and the adjacency is the complete graph. The dense path was still computing every overlap to discover this, which made the one configuration that needs no overlap computation the most expensive one and reproduced the out-of-memory failure from [#1374](https://github.com/obss/sahi/issues/1374) at 25000 boxes. The result now follows from the score order alone.

- **NMM no longer merges a keeper into itself** ([#1416](https://github.com/obss/sahi/pull/1416)). A keeper was marked by leaving its `merge_to_keep` entry at `-1`, the same value that marks a box as unclaimed, so a box processed later could claim a keeper and append it to a merge list. With tied scores on duplicate boxes this produced a keeper listed inside its own merge list, and an index reachable as both a keeper and a merged box. Keepers now point at themselves, which makes them unclaimable without changing any other outcome.

- **Zero-area boxes no longer trigger a divide-by-zero warning** ([#1416](https://github.com/obss/sahi/pull/1416)). The metric computed `inter / denom` for every pair and discarded the invalid entries afterwards, so a degenerate box emitted a `RuntimeWarning`. The division is now masked instead of the result.



### ⚡ Performance



Postprocessing on crowded and scattered layouts, `IOS / 0.3`:



| layout | boxes | NMS before | NMS after | peak memory before | peak memory after |

| ------ | ----: | ---------: | --------: | -----------------: | ----------------: |

| crowded | 33337 | 47180 ms | 135 ms | 3416 MB | 4 MB |

| crowded | 20000 | 15931 ms | 57 ms | 1232 MB | 2 MB |

| crowded | 10000 | 2717 ms | 25 ms | 311 MB | 1 MB |

| scattered | 33336 | 539 ms | 188 ms | 65 MB | 4 MB |



- **The numba backend picks its path by box density** ([#1418](https://github.com/obss/sahi/pull/1418)). Its NMS and greedy NMM loops ran an exhaustive pairwise scan whatever the input. Routing them by prediction count alone would regress crowded scenes, because the JIT loop skips suppressed candidates and stays competitive long after the numpy one stops being viable, so the neighbour count decides instead and is estimated from a sample of the boxes. The score sort was also an insertion sort, quadratic in its own right, and now uses the same `lexsort` the other backends share, which produces an identical order including ties.



| average neighbours per box, 20000 boxes | NMS before | NMS after | greedy NMM before | greedy NMM after |

| --------------------------------------: | ---------: | --------: | ----------------: | ---------------: |

| 0.0 | 909 ms | 43 ms | 842 ms | 89 ms |

| 0.8 | 781 ms | 52 ms | 757 ms | 84 ms |

| 5.1 | 495 ms | 118 ms | 479 ms | 151 ms |

| 20.1 | 241 ms | 146 ms | 236 ms | 148 ms |

| 78.9 | 141 ms | 73 ms | 143 ms | 71 ms |



## 🚀 SAHI v0.12.4 Release Notes



A patch release that fixes the `sahi` command line interface, which was broken on any installation that did not already have `matplotlib` present.



### 🐛 Fixes



- **`matplotlib` is now a declared dependency** ([#1414](https://github.com/obss/sahi/pull/1414)). `sahi.cli` imports `sahi.scripts.coco_error_analysis`, which imports `matplotlib` at module level, but `matplotlib` was never listed in `[project].dependencies` or in any extra. Because the import is eager, every `sahi` command failed on a clean install, including ones unrelated to plotting such as `sahi version`. The issue went unnoticed because `matplotlib` is usually already installed alongside other packages in a typical environment.



## 🚀 SAHI v0.12.3 Release Notes



A patch release that puts Apple Silicon GPUs to work, adds a Turkish translation of the documentation, and clears CI maintenance gathered since `0.12.2`.



### 🐛 Fixes



- **Apple MPS is now detected for device selection and postprocessing** ([#1408](https://github.com/obss/sahi/pull/1408)). `select_device()` only looked for CUDA, so macOS users fell back to CPU even with a working Metal backend. Automatic selection is now CUDA → MPS → CPU, and the `torchvision` postprocessing backend is picked when either GPU is present. Detection goes through `torch.backends.mps.is_available()`, which exists on every supported torch version and reports `False` on non-Apple builds.

- **`threading.currentThread()` replaced with `current_thread()`** ([#1392](https://github.com/obss/sahi/pull/1392)), removing a `DeprecationWarning` on newer Python versions.



### 📚 Documentation



- **Turkish translation** of the documentation, with a build step and `zensical` configuration to match ([#1401](https://github.com/obss/sahi/pull/1401), [#1402](https://github.com/obss/sahi/pull/1402), [#1404](https://github.com/obss/sahi/pull/1404)).

- Multilingual subpath links now resolve correctly ([#1403](https://github.com/obss/sahi/pull/1403)).

- Backend documentation lists MPS alongside CUDA ([#1410](https://github.com/obss/sahi/pull/1410)).



### 🧹 Maintenance & CI



- Device selection and postprocessing backend resolution are covered by tests ([#1409](https://github.com/obss/sahi/pull/1409)).

- Bumped `astral-sh/setup-uv` 8.3.2 → 9.0.0 ([#1399](https://github.com/obss/sahi/pull/1399)), `actions/setup-python` 6.3.0 → 7.0.0 ([#1400](https://github.com/obss/sahi/pull/1400)) and `actions/checkout` 7.0.0 → 7.0.1 ([#1398](https://github.com/obss/sahi/pull/1398)).

- Relaxed the `twine` requirement to `>=5.1.1,<8.0.0` ([#1406](https://github.com/obss/sahi/pull/1406)).



### ⚡ Performance



NMS with the `IOU` metric, best of 5 runs, on an Apple M2 Pro:



| boxes | numpy | numba | torchvision (MPS) |

| ----: | ----: | ----: | ----------------: |

| 100 | 0.14 ms | 0.02 ms | 1.44 ms |

| 500 | 1.53 ms | 0.36 ms | 1.42 ms |

| 1000 | 5.46 ms | 1.40 ms | 1.45 ms |

| 5000 | 81.37 ms | 34.16 ms | 4.05 ms |

| 20000 | 1237.70 ms | 462.56 ms | 11.75 ms |



Below roughly 500 boxes `numba` stays ahead, but the difference there is about a millisecond.



**Full Changelog**:

<https://github.com/obss/sahi/compare/0.12.2...0.12.3>



## 🚀 SAHI v0.12.2 Release Notes



A patch release fixing out-of-memory failures and severe slowdowns when

postprocessing large prediction sets, plus model, packaging and documentation

fixes gathered since `0.12.1`.



### 🐛 Fixes



- **Postprocessing no longer allocates an `N x N` matrix for large inputs**

  ([#1395](https://github.com/obss/sahi/pull/1395)). v0.11 used a shapely

  STRtree and only compared nearby boxes; v0.12 replaced it with a dense

  matrix that is `O(N^2)` in time and memory regardless of layout. The

  TorchVision backend had no size guard and built seven `N x N` tensors on the

  GPU, so it ran out of memory first. The greedy loops only ever use

  `matrix >= match_threshold`, never the metric values, so the thresholded

  adjacency is now built directly from the pairs an STRtree reports as

  intersecting and stored as CSR. Fixes

  [#1374](https://github.com/obss/sahi/issues/1374).

- **RF-DETR** local models can be loaded by class name, with corrected Roboflow

  docs ([#1394](https://github.com/obss/sahi/pull/1394)).

- **MMDetection** `has_mask` now handles `RepeatDataset`

  ([#1387](https://github.com/obss/sahi/pull/1387)).

- **Dependency and minimum-version checks** are enforced in `import_utils`

  ([#1377](https://github.com/obss/sahi/pull/1377)).

- All **OpenCV distributions** are kept on one version, avoiding conflicting

  installs ([#1393](https://github.com/obss/sahi/pull/1393)).



### 📚 Documentation



- Chinese translations updated and completed

  ([#1371](https://github.com/obss/sahi/pull/1371)).

- Docs default to **YOLO26** and link the Ultralytics YOLO26 page

  ([#1386](https://github.com/obss/sahi/pull/1386)), and YOLO26 is listed among

  the CLI models ([#1378](https://github.com/obss/sahi/pull/1378)).



### 🧹 Maintenance & CI



- Bumped `astral-sh/setup-uv` 8.2.0 → 8.3.2

  ([#1389](https://github.com/obss/sahi/pull/1389)) and updated

  `actions/checkout` / `actions/cache`

  ([#1385](https://github.com/obss/sahi/pull/1385)).

- Relaxed the `build` requirement to `>=0.10,<1.6`

  ([#1382](https://github.com/obss/sahi/pull/1382)).



### ⚡ Performance



33337 boxes, `IOS` metric, threshold `0.3`. Same outputs before and after

(6571 predictions for `greedy_nmm`, 4639 for `nmm`).



CPU (Intel Core i7-13850HX):



| backend | greedy_nmm before | after | nmm before | after |

| ------- | ----------------- | ----- | ---------- | ----- |

| numpy | 15.88s | 0.18s | 27.06s | 0.21s |

| torchvision | 6.22s | 0.18s | 17.34s | 0.21s |

| numba | 1.53s | 1.55s | 18.56s | 0.22s |



CUDA (RTX 4000 Ada Laptop, 12 GB):



| backend | greedy_nmm before | after | nmm before | after |

| ------- | ----------------- | ----- | ---------- | ----- |

| numpy | 15.93s | 0.26s | 27.00s | 0.21s |

| torchvision | OOM, 4.14 GiB | 0.17s | OOM, 4.14 GiB | 0.23s |

| numba | 1.09s | 1.09s | 18.82s | 0.22s |



Inputs below 2000 boxes, and any non-positive threshold, stay on the dense

path where it is faster.



**Full Changelog**:

<https://github.com/obss/sahi/compare/0.12.1...0.12.2>



## 🚀 SAHI v0.12.0 Release Notes



One of the largest SAHI releases to date, with **95 commits** since `0.11.34`

(rolling in the `0.11.35`/`0.11.36` hotfixes), featuring a re-architected

postprocessing engine, true batch inference, a torch-free core, new

open-vocabulary and segmentation models, and a full documentation overhaul.



### 🚀 Key Updates



#### ⚡ Batch inference, torch-free core & accelerated postprocessing backends



- **Batch inference**: slices are processed in batches end-to-end for major

  GPU throughput gains ([#1336](https://github.com/obss/sahi/pull/1336)).

- **Torch-free core**: the core slicing/postprocessing path no longer

  hard-depends on PyTorch; install only what your backend needs

  ([#1336](https://github.com/obss/sahi/pull/1336)).

- **Pluggable postprocessing backends**: NMS/NMM run on a selectable backend:

  **NumPy** (zero heavy deps), **Numba** (JIT-accelerated CPU), or

  **TorchVision** (GPU), auto-selected for your environment

  ([#1336](https://github.com/obss/sahi/pull/1336)).



#### 🧠 New model support



- **GroundingDINO (HuggingFace)**: zero-shot, text-prompted open-vocabulary

  detection through SAHI's sliced pipeline, with a dedicated demo notebook

  ([#1361](https://github.com/obss/sahi/pull/1361)).

- **Universal segmentation from HuggingFace**

  ([#1360](https://github.com/obss/sahi/pull/1360)).

- **RF-DETR-Seg** segmentation models

  ([#1315](https://github.com/obss/sahi/pull/1315)).

- **YOLOE** detection model ([#1268](https://github.com/obss/sahi/pull/1268)).

- **YOLO-World** open-vocabulary detection

  ([#1267](https://github.com/obss/sahi/pull/1267)).

- **YOLO26** support across the Ultralytics backend, CLI, docs, and notebooks

  ([#1321](https://github.com/obss/sahi/pull/1321),

  [#1322](https://github.com/obss/sahi/pull/1322),

  [#1356](https://github.com/obss/sahi/pull/1356)).



#### 🎚️ Finer control over slicing & postprocessing



- **`force_postprocess_type`** in `get_sliced_prediction`

  ([#1346](https://github.com/obss/sahi/pull/1346)).

- **Per-call `confidence_threshold` override** across prediction APIs

  ([#1352](https://github.com/obss/sahi/pull/1352)).

- **Progress bar + progress callback** for `get_sliced_prediction` in both the

  Python API and CLI ([#1255](https://github.com/obss/sahi/pull/1255)).



#### 📚 Documentation



- Migrated docs to **Zensical** with full code typing & formatting cleanup

  ([#1344](https://github.com/obss/sahi/pull/1344)).

- **Chinese (zh) translation** added and kept in sync

  ([#1253](https://github.com/obss/sahi/pull/1253),

  [#1332](https://github.com/obss/sahi/pull/1332),

  [#1347](https://github.com/obss/sahi/pull/1347)).

- New API reference, postprocessing backends guide, security policy, and Code

  of Conduct ([#1257](https://github.com/obss/sahi/pull/1257),

  [#1272](https://github.com/obss/sahi/pull/1272),

  [#1349](https://github.com/obss/sahi/pull/1349)).



### ✨ Performance & Improvements



- **Significantly faster post-processing**: NMS, NMM, and GREEDYNMM now use a

  shapely `STRtree` spatial index, dramatically speeding up merging on images

  with many slices/detections ([#1248](https://github.com/obss/sahi/pull/1248)).

- Faster `read_image_as_pil` for quicker slicing throughput

  ([#1353](https://github.com/obss/sahi/pull/1353)).

- Improved performance & resource management in prediction and slicing

  ([#1263](https://github.com/obss/sahi/pull/1263)).

- Better `nms` performance with correct empty-prediction handling

  ([#1288](https://github.com/obss/sahi/pull/1288)).

- Replaced `pybboxes` with a lightweight in-house `yolo_bbox_to_voc_bbox`

  ([#1320](https://github.com/obss/sahi/pull/1320)) and removed the `pybboxes` /

  pinned `opencv-python` constraints

  ([#1325](https://github.com/obss/sahi/pull/1325)).



### 🐞 Bug Fixes



- Fixed empty bounding boxes caused by an empty

  `shapely_annotation.multipolygon`

  ([#1140](https://github.com/obss/sahi/pull/1140)).

- Fixed invalid segmentation masks for Detectron2 models

  ([#1262](https://github.com/obss/sahi/pull/1262)).

- Corrected margin calculation in `BoundingBox`

  ([#1286](https://github.com/obss/sahi/pull/1286)).

- Fixed CHW-format image handling in `read_image_as_pil`

  ([#1287](https://github.com/obss/sahi/pull/1287)).

- Validate overlap ratios in `get_slice_bboxes` (must be `< 1.0`)

  ([#1285](https://github.com/obss/sahi/pull/1285)).

- Corrected error message for invalid model path in `RTDetrDetectionModel`

  ([#1266](https://github.com/obss/sahi/pull/1266)).

- Fixed incorrect type annotations in the postprocess module

  ([#1327](https://github.com/obss/sahi/pull/1327)).

- Ultralytics model supports additional formats with improved task handling

  ([#1321](https://github.com/obss/sahi/pull/1321)).

- Added `pywinpty` for Windows dev compatibility

  ([#1319](https://github.com/obss/sahi/pull/1319)).



### 🧹 Maintenance & CI



- Pinned all GitHub Actions to commit SHAs for supply-chain security

  ([#1351](https://github.com/obss/sahi/pull/1351)).

- Multi-OS CI matrix and clearer workflow naming

  ([#1334](https://github.com/obss/sahi/pull/1334)).

- Bumped to Python 3.12/3.13 in CI and docs

  ([#1259](https://github.com/obss/sahi/pull/1259),

  [#1260](https://github.com/obss/sahi/pull/1260)).

- Removed deprecated YOLOv5 helpers, legacy `requirements.txt`, MMDet workflow,

  and unused Netlify config ([#1326](https://github.com/obss/sahi/pull/1326),

  [#1342](https://github.com/obss/sahi/pull/1342),

  [#1341](https://github.com/obss/sahi/pull/1341),

  [#1335](https://github.com/obss/sahi/pull/1335)).

- `numpy<3.0`, `torchvision 0.23.0`, and many Dependabot dependency bumps (now

  also covering pip).



### 🙌 New Contributors



- @vinnik-dmitry07 made their first contribution in

  [#1140](https://github.com/obss/sahi/pull/1140)

- @nikvo1 made their first contribution in

  [#1248](https://github.com/obss/sahi/pull/1248)

- Christopher Field (@volks73) made their first contribution in

  [#1262](https://github.com/obss/sahi/pull/1262)

- Haotian Gong (@ZephyrKeXiner) made their first contribution in

  [#1253](https://github.com/obss/sahi/pull/1253)

- Yogendra Singh (@yogendrasinghx) made their first contribution in

  [#1326](https://github.com/obss/sahi/pull/1326)

- Ivan Buldakov (@ibuldakov) made their first contribution in

  [#1315](https://github.com/obss/sahi/pull/1315)

- Vignesh Suresh (@srikrishnavignesh) made their first contribution in

  [#1360](https://github.com/obss/sahi/pull/1360)

- Ömer Günaydın (@siromermer) made their first contribution in

  [#1361](https://github.com/obss/sahi/pull/1361)



**Full Changelog**:

<https://github.com/obss/sahi/compare/0.11.34...0.12.0>



## 🚀 SAHI v0.11.31 Release Notes



We're excited to announce SAHI v0.11.31 with important bug fixes and

improvements!



## 🆕 What's Changed



- Make Category immutable and add tests by @gboeer in

  <https://github.com/obss/sahi/pull/1206>

- Update docstring for greedy_nmm by @kikefdezl in

  <https://github.com/obss/sahi/pull/1205>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/1208>



## 🙌 New Contributors



- @kikefdezl made their first contribution in

  <https://github.com/obss/sahi/pull/1205>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.30...0.11.31>



## 🚀 SAHI v0.11.30 Release Notes



We're excited to announce SAHI v0.11.30 with improved performance tracking,

enhanced testing infrastructure, and better developer experience!



### 📈 Milestones



- **Academic papers citing SAHI reached 400!**

  ([#1168](https://github.com/obss/sahi/pull/1168))



### 🚀 Key Updates



#### ⚡️ Performance & Monitoring



- **Fixed postprocess duration tracking** in `get_sliced_prediction` - now

  properly separates slice, prediction, and postprocess timings for accurate

  performance monitoring ([#1201](https://github.com/obss/sahi/pull/1201)) -

  Thanks @Toprak2!



#### 🧩 Framework Updates



- **Refactored Ultralytics support** with ONNX model support and better

  compatibility ([#1184](https://github.com/obss/sahi/pull/1184))

- **Updated TorchVision support** to latest API

  ([#1182](https://github.com/obss/sahi/pull/1182))

- **Improved Detectron2 support** with better config handling to prevent

  KeyError issues ([#1116](https://github.com/obss/sahi/pull/1116)) - Thanks

  @Arnesh1411!

- **Added Roboflow framework support** for RF-DETR models from the Roboflow

  Universe ([#1161](https://github.com/obss/sahi/pull/1161)) - Thanks @nok!

- **Removed deepsparse integration** as the framework is no longer maintained

  ([#1164](https://github.com/obss/sahi/pull/1164))



#### 🧪 Testing Infrastructure



- **Migrated test suite to pytest**

  ([#1187](https://github.com/obss/sahi/pull/1187))

  - Tests now run faster with better parallel execution

  - Extended Python version coverage (3.8, 3.9, 3.10, 3.11, 3.12)

  - Updated to more recent PyTorch versions for better compatibility testing

  - Improved test organization and maintainability

- **Refactored MMDetection tests** for better reliability

  ([#1185](https://github.com/obss/sahi/pull/1185))



#### 💻 Developer Experience



- **Added Context7 MCP integration** for AI-assisted development

  ([#1198](https://github.com/obss/sahi/pull/1198))

  - SAHI's documentation is now

    [indexed in Context7 MCP](https://context7.com/obss/sahi)

  - Provides AI coding assistants with up-to-date, version-specific code

    examples

  - Includes [llms.txt](https://context7.com/obss/sahi/llms.txt) file for

    AI-readable documentation

  - Check out the

    [Context7 MCP installation guide](https://github.com/upstash/context7#%EF%B8%8F-installation)

    to integrate SAHI docs with your AI workflow



### 🛠️ Improvements



#### 🧹 Code Quality & Safety



- **Immutable bounding boxes** for thread-safe operations

  ([#1194](https://github.com/obss/sahi/pull/1194),

  [#1191](https://github.com/obss/sahi/pull/1191)) - Thanks @gboeer!

- **Enhanced type hints and docstrings** throughout the codebase

  ([#1195](https://github.com/obss/sahi/pull/1195)) - Thanks @gboeer!

- **Overloaded operators for prediction scores** enabling intuitive score

  comparisons ([#1190](https://github.com/obss/sahi/pull/1190)) - Thanks

  @gboeer!

- **PyTorch is now a soft dependency** improving flexibility

  ([#1162](https://github.com/obss/sahi/pull/1162)) - Thanks @ducviet00!



### 🏗️ Infrastructure & Stability



- **Improved dependency management** and documentation

  ([#1183](https://github.com/obss/sahi/pull/1183))

- **Enhanced pyproject.toml configuration** for better package management

  ([#1181](https://github.com/obss/sahi/pull/1181))

- **Optimized CI/CD workflows** for MMDetection tests

  ([#1186](https://github.com/obss/sahi/pull/1186))



### 🐛 Bug Fixes



- Fixed CUDA device selection to support devices other than cuda:0

  ([#1158](https://github.com/obss/sahi/pull/1158)) - Thanks @0xf21!

- Corrected parameter naming from 'confidence' to 'threshold' for consistency

  ([#1180](https://github.com/obss/sahi/pull/1180)) - Thanks @nok!

- Fixed regex string formatting in device selection function

  ([#1165](https://github.com/obss/sahi/pull/1165))

- Resolved torch import errors when PyTorch is not installed

  ([#1172](https://github.com/obss/sahi/pull/1172)) - Thanks @ducviet00!

- Fixed model instantiation issues with `AutoDetectionModel.from_pretrained`

  ([#1158](https://github.com/obss/sahi/pull/1158))



### 📦 Dependencies



- Updated OpenCV packages from 4.10.0.84 to 4.11.0.86

  ([#1171](https://github.com/obss/sahi/pull/1171)) - Thanks @ducviet00-h2!

- Removed unmaintained matplotlib-stubs dependency

  ([#1169](https://github.com/obss/sahi/pull/1169))

- Cleaned up unused configuration files

  ([#1199](https://github.com/obss/sahi/pull/1199))



### 📚 Documentation



- Added context7.json for better AI tool integration

  ([#1200](https://github.com/obss/sahi/pull/1200))

- Updated README with new contributors

  ([#1175](https://github.com/obss/sahi/pull/1175),

  [#1179](https://github.com/obss/sahi/pull/1179))

- Added Roboflow+SAHI Colab tutorial link

  ([#1177](https://github.com/obss/sahi/pull/1177))



### 🙏 Acknowledgments



Special thanks to all contributors who made this release possible: @nok,

@gboeer, @Toprak2, @Arnesh1411, @0xf21, @ducviet00, @ducviet00-h2, @p-constant,

and @fcakyon!



---



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.24...0.11.30>



## 🚀 SAHI v0.11.29 Release Notes



### 🆕 What's Changed



- Make bounding box immutable by @gboeer in

  <https://github.com/obss/sahi/pull/1194>

- Improve type hints and docstrings by @gboeer in

  <https://github.com/obss/sahi/pull/1195>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/1196>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.28...0.11.29>



## 🚀 SAHI v0.11.28 Release Notes



### 🆕 What's Changed



- Add overloaded operators for prediction score by @gboeer in

  <https://github.com/obss/sahi/pull/1190>

- Improve detectron2 support by @Arnesh1411 in

  <https://github.com/obss/sahi/pull/1116>

- Use immutable arguments for bounding boxes by @gboeer in

  <https://github.com/obss/sahi/pull/1191>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/1192>



### 🙌 New Contributors



- @Arnesh1411 made their first contribution in

  <https://github.com/obss/sahi/pull/1116>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.27...0.11.28>



## 🚀 SAHI v0.11.27 Release Notes



## 🆕 What's Changed



- fix: Update inference method to use 'threshold' instead of 'confidence' by

  @nok in <https://github.com/obss/sahi/pull/1180>

- Update README.md by @nok in <https://github.com/obss/sahi/pull/1179>

- improve pyproject.toml by @fcakyon in <https://github.com/obss/sahi/pull/1181>

- Refactor dependency management and some docs by @fcakyon in

  <https://github.com/obss/sahi/pull/1183>

- update: refactor ultralytics support by @fcakyon in

  <https://github.com/obss/sahi/pull/1184>

- Refactor mmdet tests by @fcakyon in <https://github.com/obss/sahi/pull/1185>

- update torchvision support to latest api by @fcakyon in

  <https://github.com/obss/sahi/pull/1182>

- optimize mmdet workflow trigger condition by @fcakyon in

  <https://github.com/obss/sahi/pull/1186>

- Migrate tests to pytest by @fcakyon in

  <https://github.com/obss/sahi/pull/1187>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/1188>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.26...0.11.27>



## 🚀 SAHI v0.11.26 Release Notes



### 🆕 What's Changed



- Bump opencv packages from `4.10.0.84` to `4.11.0.86` by @ducviet00-h2 in

  <https://github.com/obss/sahi/pull/1171>

- Add new framework Roboflow (RFDETR models) by @nok in

  <https://github.com/obss/sahi/pull/1161>

- add new contributors to readme by @fcakyon in

  <https://github.com/obss/sahi/pull/1175>

- add roboflow+sahi colab url to readme by @fcakyon in

  <https://github.com/obss/sahi/pull/1177>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/1176>



### 🙌 New Contributors



- @ducviet00-h2 made their first contribution in

  <https://github.com/obss/sahi/pull/1171>

- @nok made their first contribution in <https://github.com/obss/sahi/pull/1161>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.25...0.11.26>



## 🚀 SAHI v0.11.25 Release Notes



### 🆕 What's Changed



- update sahi citation in readme by @fcakyon in

  <https://github.com/obss/sahi/pull/1168>

- remove matplotlib-stubs as its not maintained by @fcakyon in

  <https://github.com/obss/sahi/pull/1169>

- Fix torch import errors by @ducviet00 in

  <https://github.com/obss/sahi/pull/1172>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/1173>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.24...0.11.25>



## 🚀 SAHI v0.11.24 Release Notes



### 🆕 What's Changed



- Fix typo and scripts URL by @gboeer in

  <https://github.com/obss/sahi/pull/1155>

- fix ci workflow bug by @Dronakurl in <https://github.com/obss/sahi/pull/1156>

- [DOC] Fix typos by @gboeer in <https://github.com/obss/sahi/pull/1157>

- Remove deepsparse integration by @fcakyon in

  <https://github.com/obss/sahi/pull/1164>

- Fix: Make pytorch is not a hard dependency by @ducviet00 in

  <https://github.com/obss/sahi/pull/1162>

- fix: specify a device other than cuda:0 by @0xf21 in

  <https://github.com/obss/sahi/pull/1158>

- fix: correct regex string formatting in select_device function by @fcakyon in

  <https://github.com/obss/sahi/pull/1165>

- add TensorrtExecutionProvider to yolov8onnx by @p-constant in

  <https://github.com/obss/sahi/pull/1091>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/1166>



### 🙌 New Contributors



- @gboeer made their first contribution in

  <https://github.com/obss/sahi/pull/1155>

- @ducviet00 made their first contribution in

  <https://github.com/obss/sahi/pull/1162>

- @0xf21 made their first contribution in

  <https://github.com/obss/sahi/pull/1158>

- @p-constant made their first contribution in

  <https://github.com/obss/sahi/pull/1091>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.23...0.11.24>



## 🚀 SAHI v0.11.23 Release Notes



### 🆕 What's Changed



- fix(CI): numpy dependency fixes #1119 by @Dronakurl in

  <https://github.com/obss/sahi/pull/1144>

- Fix: Predict cannot find TIF files in source directory by @dibunker in

  <https://github.com/obss/sahi/pull/1142>

- Fixed typos in demo Notebooks by @picjul in

  <https://github.com/obss/sahi/pull/1150>

- fix: Fix Polygon Repair and Empty Polygon Issues, see #1118 by @mario-dg in

  <https://github.com/obss/sahi/pull/1138>

- improve package ci logging by @fcakyon in

  <https://github.com/obss/sahi/pull/1151>



### 🙌 New Contributors



- @dibunker made their first contribution in

  <https://github.com/obss/sahi/pull/1142>

- @picjul made their first contribution in

  <https://github.com/obss/sahi/pull/1150>

- @mario-dg made their first contribution in

  <https://github.com/obss/sahi/pull/1138>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.22...0.11.23>



## 🚀 SAHI v0.11.22 Release Notes



### 🆕 What's Changed



- Improve support for latest mmdet (v3.3.0) by @fcakyon in

  <https://github.com/obss/sahi/pull/1129>

- Improve support for latest yolov5-pip and ultralytics versions by @fcakyon in

  <https://github.com/obss/sahi/pull/1130>

- support latest huggingface/transformers models by @fcakyon in

  <https://github.com/obss/sahi/pull/1131>

- refctor coco to yolo conversion, update docs by @fcakyon in

  <https://github.com/obss/sahi/pull/1132>

- bump version by @fcakyon in <https://github.com/obss/sahi/pull/1134>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.21...0.11.22>



### 📚 Core Documentation Files



#### 📦 [Prediction Utilities](predict.md)



- Detailed guide for performing object detection inference

- Standard and sliced inference examples

- Batch prediction usage

- Class exclusion during inference

- Visualization parameters and export formats

- Interactive examples with various model integrations (YOLOv8, MMDetection,

  etc.)



#### ✂️ [Slicing Utilities](slicing.md)



- Guide for slicing large images and datasets

- Image slicing examples

- COCO dataset slicing examples

- Interactive demo notebook reference



#### 🐒 [COCO Utilities](coco.md)



- Comprehensive guide for working with COCO format datasets

- Dataset creation and manipulation

- Slicing COCO datasets

- Dataset splitting (train/val)

- Category filtering and updates

- Area-based filtering

- Dataset merging

- Format conversion (COCO ↔ YOLO)

- Dataset sampling utilities

- Statistics calculation

- Result validation



#### 💻 [CLI Commands](cli.md)



- Complete reference for SAHI command-line interface

- Prediction commands

- FiftyOne integration

- COCO dataset operations

- Environment information

- Version checking

- Custom script usage



#### 👁️ [FiftyOne Integration](fiftyone.md)



- Guide for visualizing and analyzing predictions with FiftyOne

- Dataset visualization

- Result exploration

- Interactive analysis



#### 📓 Interactive Examples



All documentation files are complemented by interactive Jupyter notebooks in the

[demo directory](https://github.com/obss/sahi/tree/main/demo):



- `slicing.ipynb` - Slicing operations demonstration

- `inference_for_ultralytics.ipynb` - YOLOv8/YOLO11/YOLO12 integration

- `inference_for_yolov5.ipynb` - YOLOv5 integration

- `inference_for_mmdetection.ipynb` - MMDetection integration

- `inference_for_huggingface.ipynb` - HuggingFace models integration

- `inference_for_torchvision.ipynb` - TorchVision models integration

- `inference_for_rtdetr.ipynb` - RT-DETR integration

- `inference_for_sparse_yolov5.ipynb` - DeepSparse optimized inference



### 🚦 Getting Started



If you're new to SAHI:



1. Start with the [prediction utilities](predict.md) to understand basic

   inference

2. Explore the [slicing utilities](slicing.md) to learn about processing large

   images

3. Check out the [CLI commands](cli.md) for command-line usage

4. Dive into [COCO utilities](coco.md) for dataset operations

5. Try the interactive notebooks in the [demo directory](https://github.com/obss/sahi/tree/main/demo) for hands-on

   experience



## 🚀 SAHI v0.11.21 Release Notes



### 🆕 What's Changed



- Exclude classes from inference using pretrained or custom models by @gguzzy in

  <https://github.com/obss/sahi/pull/1104>

- pyproject.toml, pre-commit, ruff, uv and typing issues, fixes #1119 by

  @Dronakurl in <https://github.com/obss/sahi/pull/1120>

- add class exclusion example into predict docs by @gguzzy in

  <https://github.com/obss/sahi/pull/1125>

- Add OBB demo by @fcakyon in <https://github.com/obss/sahi/pull/1126>

- fix a type hint typo in predict func by @fcakyon in

  <https://github.com/obss/sahi/pull/1111>

- Remove numpy<2 upper pin by @weiji14 in

  <https://github.com/obss/sahi/pull/1112>

- fix ci badge on readme by @fcakyon in <https://github.com/obss/sahi/pull/1124>

- fix version in pyproject.toml by @fcakyon in

  <https://github.com/obss/sahi/pull/1127>



### 🙌 New Contributors



- @Dronakurl made their first contribution in

  <https://github.com/obss/sahi/pull/1120>

- @gguzzy made their first contribution in

  <https://github.com/obss/sahi/pull/1104>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.20...0.11.21>



## 🚀 SAHI v0.11.20 Release Notes



### 🆕 What's Changed



- add yolo11 and ultralytics obb task support by @fcakyon in

  <https://github.com/obss/sahi/pull/1109>

- support latest opencv version by @fcakyon in

  <https://github.com/obss/sahi/pull/1106>

- simplify yolo detection model code by @fcakyon in

  <https://github.com/obss/sahi/pull/1107>

- Pin shapely>2.0.0 by @weiji14 in <https://github.com/obss/sahi/pull/1101>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.19...0.11.20>



## 🚀 SAHI v0.11.19 Release Notes



### 🆕 What's Changed



- fix ci actions by @fcakyon in <https://github.com/obss/sahi/pull/1073>

- Update has_mask method for mmdet models (handle an edge case) by @ccomkhj in

  <https://github.com/obss/sahi/pull/1066>

- Another self-intersection corner case handling by @sergiev in

  <https://github.com/obss/sahi/pull/982>

- Update README.md by @fcakyon in <https://github.com/obss/sahi/pull/1077>

- drop non-working yolonas support by @fcakyon in

  <https://github.com/obss/sahi/pull/1097>

- drop yolonas support part2 by @fcakyon in

  <https://github.com/obss/sahi/pull/1098>

- Update has_mask method for mmdet models (handle ConcatDataset) by @ccomkhj in

  <https://github.com/obss/sahi/pull/1092>



### 🙌 New Contributors



- @ccomkhj made their first contribution in

  <https://github.com/obss/sahi/pull/1066>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.18...0.11.19>



## 🚀 SAHI v0.11.18 Release Notes



### 🆕 What's Changed



- add yolov8 mask support, improve mask processing speed by 4-5x by @mayrajeo in

  <https://github.com/obss/sahi/pull/1039>

- fix has_mask method for mmdet models by @Alias-z in

  <https://github.com/obss/sahi/pull/1054>

- Fix `TypeError: 'GeometryCollection' object is not subscriptable` when slicing

  COCO by @Alias-z in <https://github.com/obss/sahi/pull/1047>

- support opencv-python version 4.9 by @iokarkan in

  <https://github.com/obss/sahi/pull/1041>

- add upperlimit to numpy dep by @fcakyon in

  <https://github.com/obss/sahi/pull/1057>

- add more unit tests by @MMerling in <https://github.com/obss/sahi/pull/1048>

- upgrade ci actions by @fcakyon in <https://github.com/obss/sahi/pull/1049>



### 🙌 New Contributors



- @iokarkan made their first contribution in

  <https://github.com/obss/sahi/pull/1041>

- @MMerling made their first contribution in

  <https://github.com/obss/sahi/pull/1048>

- @Alias-z made their first contribution in

  <https://github.com/obss/sahi/pull/1047>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.16...0.11.18>



## 🚀 SAHI v0.11.16 Release Notes



## 🚀 SAHI v0.11.15 Release Notes



## 🚀 SAHI v0.11.14 Release Notes



### 🆕 What's Changed



- support Deci-AI YOLO-NAS models by @ssahinnkadir in

  <https://github.com/obss/sahi/pull/874>

- Significant speed improvement for Detectron2 models by @MyosQ in

  <https://github.com/obss/sahi/pull/865>

- support ultralytics>=8.0.99 by @eVen-gits in

  <https://github.com/obss/sahi/pull/873>

- Documentation typo, and missing value by @Hamzalopode in

  <https://github.com/obss/sahi/pull/859>

- update version by @fcakyon in <https://github.com/obss/sahi/pull/876>

- update black version by @fcakyon in <https://github.com/obss/sahi/pull/877>



### 🙌 New Contributors



- @Hamzalopode made their first contribution in

  <https://github.com/obss/sahi/pull/859>

- @eVen-gits made their first contribution in

  <https://github.com/obss/sahi/pull/873>

- @MyosQ made their first contribution in

  <https://github.com/obss/sahi/pull/865>



**Full Changelog**: <https://github.com/obss/sahi/compare/0.11.13...0.11.14>



## 🚀 SAHI v0.11.13 Release Notes



## 🚀 SAHI v0.11.12 Release Notes



## 🚀 SAHI v0.11.11 Release Notes



## 🚀 SAHI v0.11.10 Release Notes



## 🚀 SAHI v0.11.9 Release Notes



## 🚀 SAHI v0.11.8 Release Notes



## 🚀 SAHI v0.11.7 Release Notes



## 🚀 SAHI v0.11.6 Release Notes



## 🚀 SAHI v0.11.5 Release Notes



## 🚀 SAHI v0.11.4 Release Notes



## 🚀 SAHI v0.11.3 Release Notes



## 🚀 SAHI v0.11.2 Release Notes



## 🚀 SAHI v0.11.1 Release Notes