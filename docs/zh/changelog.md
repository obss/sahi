---
hide:
  - navigation
tags:
  - changelog
  - release-notes
---

# 📝 更新日志

## 🚀 SAHI v0.20.3 发布说明

这是一个小版本，改进了 STITCH 对长目标的合并。

### ✨ 改进

- **`postprocess_type="STITCH"` 会将跨越多个切片的长目标拼接起来** ([#1688](https://github.com/obss/sahi/pull/1688))。此前，如果没有任何切片或整张图像的预测看到完整目标，它会保持为多个部分。使用 YOLO26s、320 切片且不使用整张图像时，AP 在 COCO 上从 35.0 提高到 42.0，在 VisDrone 上从 19.4 提高到 19.8。使用整张图像时基本不变。默认方式仍是 `GREEDYNMM`。

### 🙏 致谢

感谢 [@onuralpszr](https://github.com/onuralpszr) 为此版本所做的工作，也感谢参与[这个关于细长目标的讨论](https://github.com/obss/sahi/discussions/1675)的每一个人，此改进正源于此。

## 🚀 SAHI v0.20.2 发布说明

这是一个修复版本，涉及 COCO 数据集、旋转目标以及 TIFF 和 AVIF 图像，同时加快了 STITCH 合并和 PNG 保存。

如果您使用 `export_as_yolo` 并设置了 `mp=True`，请更新。当不同文件夹中的图像同名时，它可能会覆盖原始图像。

### 🐛 修复

- **并行 YOLO 导出不再覆盖同名图像** ([#1682](https://github.com/obss/sahi/pull/1682))。此前还会漏掉其中许多标签。
- **切片 OBB 预测会保留并排的旋转目标** ([#1674](https://github.com/obss/sahi/pull/1674))，例如港口中的船只。
- **RLE 掩码会作为多边形加载** ([#1670](https://github.com/obss/sahi/pull/1670))。此前 `Coco` 和 `slice_coco` 使用边界框代替掩码。
- **`merge` 会保留第二个数据集的类别** ([#1672](https://github.com/obss/sahi/pull/1672))，更新或合并类别时也会保留 supercategory ([#1671](https://github.com/obss/sahi/pull/1671))。
- **将边界框裁剪到图像范围内时会保留预测结果** ([#1673](https://github.com/obss/sahi/pull/1673))。
- **使用 `use_threads=True` 加载时会抛出错误并保持图像顺序** ([#1683](https://github.com/obss/sahi/pull/1683))。此前一个错误的标注可能导致部分图像缺失，且没有任何提示。
- **`add_bbox_and_area_to_coco` 支持 RLE 掩码和只有边界框的标注** ([#1684](https://github.com/obss/sahi/pull/1684))。`count_images_with_category` 现在会将没有标注的图像计入总数，因此频率可能比以前低。
- **带 alpha 波段的 TIFF 图像保持原有颜色** ([#1676](https://github.com/obss/sahi/pull/1676))。
- **旋转的 AVIF 照片会被正确转正** ([#1679](https://github.com/obss/sahi/pull/1679))，`read_image` 也可以读取旋转的 TIFF 文件。
- **自动切片尺寸适用于非常细长的图像** ([#1677](https://github.com/obss/sahi/pull/1677))。此前会无限循环。
- **使用 `uint8` 等小数值类型的 COCO 边界框保持正确的大小** ([#1678](https://github.com/obss/sahi/pull/1678))。

### ⚡ 性能

- **边界框很多时 STITCH 合并更快** ([#1680](https://github.com/obss/sahi/pull/1680))，6,000 个边界框从 146 毫秒降到 21 毫秒。
- **保存 PNG 图片和切片更快** ([#1681](https://github.com/obss/sahi/pull/1681))。在我们的测试中，`slice_coco` 处理每张 4K 图像从 75 毫秒降到 52 毫秒。像素不变，切片文件大约 15%。
- **`split_coco_as_train_val` 约快 5 倍** ([#1685](https://github.com/obss/sahi/pull/1685))。名为 `cars` 的数据集拆分后分别命名为 `cars_train` 和 `cars_val`。

### 📚 文档

- **切片推理指南新增了关于线程和无 GIL Python 的建议** ([#1686](https://github.com/obss/sahi/pull/1686))，提供英文、土耳其文和中文版本。

### 🙏 致谢

感谢 [@panyapat-wongdee](https://github.com/panyapat-wongdee)、[@alialrikabi313](https://github.com/alialrikabi313)、[@BigSmoKe07](https://github.com/BigSmoKe07)、[@baimocn](https://github.com/baimocn)、[@Honorllq](https://github.com/Honorllq) 和 [@onuralpszr](https://github.com/onuralpszr) 为此版本所做的工作。

## 🚀 SAHI v0.20.1 发布说明

这是一个小版本，修复了 TorchVision 检查点、HuggingFace 类别名称和 LSNMS 的三个问题。

### 🐛 修复

- **在 GPU 上保存的 TorchVision 检查点可以在没有 GPU 的机器上加载** ([#1666](https://github.com/obss/sahi/pull/1666))。权重现在会加载到模型运行的设备上。
- **HuggingFace 模型会使用传入的 `category_mapping`** ([#1667](https://github.com/obss/sahi/pull/1667))。此前它会被忽略。未列出的类别保留模型中的名称。
- **LSNMS 能区分大于 255 的类别 id** ([#1668](https://github.com/obss/sahi/pull/1668))，因此类别 257 的框不会再因类别 1 而被丢弃。它也接受空的预测列表。

### 🙏 致谢

感谢 [@panyapat-wongdee](https://github.com/panyapat-wongdee) 和 [@onuralpszr](https://github.com/onuralpszr) 为此版本所做的工作。

## 🚀 SAHI v0.20.0 发布说明

此版本新增 STITCH 合并方式，用于处理被切片边缘截断的目标；`sahi predict` 保存图片时的速度约为原来的两倍；并修复了 Roboflow Universe 模型、命令行参数值和边界框面积的问题。

### ✨ 新功能

- **`postprocess_type="STITCH"` 优先保留完整的边界框，而不是被切片边缘截断的边界框** ([#1660](https://github.com/obss/sahi/pull/1660), [#1663](https://github.com/obss/sahi/pull/1663))。位于切片边缘的目标得到的边界框偏小。如果其他切片或整张图像看到了完整目标，STITCH 会丢弃被截断的框；如果都没有看到，则将各部分拼接起来。在我们的测试中，使用 YOLO26m 时 AP 在 COCO 上从 49.8 提高到 53.4，在 VisDrone 上从 20.5 提高到 21.4。默认方式仍是 `GREEDYNMM`。
- **Roboflow `inference` 和 `rfdetr` 可以在 Python 3.14 上安装** ([#1649](https://github.com/obss/sahi/pull/1649))。`roboflow` 可选依赖现在需要 `inference` 1.12.0 或更高版本。

### ⚡ 性能

- **`predict` 在预测下一张图像的同时保存图片** ([#1656](https://github.com/obss/sahi/pull/1656))。加上下面两项改进，用 YOLO26n 处理一张 4K 照片从 144 毫秒降到 61 毫秒，用 YOLO11n-seg 处理掩码时从 291 毫秒降到 132 毫秒。
- **绘制掩码更快** ([#1659](https://github.com/obss/sahi/pull/1659))，因为只填充目标覆盖的区域。
- **在 GPU 上将 Ultralytics 掩码转换为多边形更快** ([#1647](https://github.com/obss/sahi/pull/1647))，在我们的 4K 图像测试中快 3 至 8 倍。
- **保存 PNG 切片更快** ([#1658](https://github.com/obss/sahi/pull/1658))，在我们的测试中每张图像从 55 毫秒降到 42 毫秒。像素不变，文件大几个百分点。
- **Detectron2 掩码只转换一次，不再转换两次** ([#1648](https://github.com/obss/sahi/pull/1648))，100 个掩码从 27 毫秒降到 8 毫秒。

### 🐛 修复

- **Roboflow Universe 模型得到正确的颜色** ([#1646](https://github.com/obss/sahi/pull/1646))。此前红色和蓝色被互换，因此结果会有所变化。
- **对多张图像进行 Roboflow 预测时，每张图像返回一个列表** ([#1648](https://github.com/obss/sahi/pull/1648))。
- **Torchvision 和 RF-DETR 会跳过空掩码** ([#1648](https://github.com/obss/sahi/pull/1648))，不再中断运行。
- **使用 `uint8`、`uint16` 等小数值类型的边界框面积正确** ([#1661](https://github.com/obss/sahi/pull/1661))。此前 `uint16` 类型的 512 x 512 边界框面积为 0。
- **`--exclude_classes_by_name person` 和 `--exclude_classes_by_id 0` 支持单个值** ([#1651](https://github.com/obss/sahi/pull/1651))。此前它们会被忽略。
- **命令行中的文本值保持输入时的原样** ([#1654](https://github.com/obss/sahi/pull/1654))，因此名为 `2024` 的文件夹或名为 `exp#2` 的运行都可以正常使用。
- **COCO 误差分析会等工作进程完成** ([#1652](https://github.com/obss/sahi/pull/1652))后再停止它们。

### 📚 文档

- **首页和快速入门的开头更加友好** ([#1650](https://github.com/obss/sahi/pull/1650), [#1653](https://github.com/obss/sahi/pull/1653))，并附有简短示例，包括英文、土耳其文和中文版本。
- **三种语言的内容重新保持一致** ([#1662](https://github.com/obss/sahi/pull/1662))，并补充了此前没有说明的命令行选项。
- **`sahi coco` 示例使用命令实际接受的参数** ([#1655](https://github.com/obss/sahi/pull/1655))。

### 🙏 致谢

感谢 [@sinanonur](https://github.com/sinanonur)、[@hassaanch23](https://github.com/hassaanch23)、[@Honorllq](https://github.com/Honorllq) 和 [@onuralpszr](https://github.com/onuralpszr) 为此版本所做的工作。

## 🚀 SAHI v0.19.0 发布说明

此版本去掉了 shapely，新增切片预测的预设，加快了 COCO 加载和切片，并修复了 COCO 类别、多边形、16 位图像和文件夹预测的问题。

🎆 **新年快乐！** 感谢这一年里使用 SAHI、反馈问题或提交修复的每一个人。祝大家新的一年健康快乐，每个小目标都能被找到。✨

### ✨ 新功能

- **SAHI 不再需要 `shapely`** ([#1642](https://github.com/obss/sahi/pull/1642))。内置的小型多边形模块负责裁剪、计算面积和合并轮廓。SAHI 的依赖从 4 个减少到 3 个：`opencv-python`、`pillow` 和 `numpy`。
- **用一个参数即可通过预设配置切片预测** ([#1612](https://github.com/obss/sahi/pull/1612))。将 `preset="balanced"`、`"fast"`、`"precise"` 或自己的 YAML 文件传给 `AutoDetectionModel.from_pretrained`，或在 `sahi predict` 中使用 `--preset`。自己传入的值优先。在 GPU 上用 YOLO26 模型处理无人机图像时，`balanced` 比默认设置快 1.7 至 3.4 倍。
- **`get_slice_predictions` 返回合并前每个切片的预测结果** ([#1629](https://github.com/obss/sahi/pull/1629))，可以查看目标由哪个切片检测到，或用自己的方式合并。
- **RF-DETR 的 Atto、Femto、Pico、XLarge 和 2XLarge 模型可以按名称加载** ([#1636](https://github.com/obss/sahi/pull/1636))，需要安装 `rfdetr[plus]`。

### ⚡ 性能

- **带多边形的 COCO 数据集加载和切片更快** ([#1642](https://github.com/obss/sahi/pull/1642))。在我们的测试中，加载从 398 毫秒降到 87 毫秒，切片从 3.7 秒降到 2.2 秒。对 100,000 个框执行 NMS 从 168 毫秒降到 89 毫秒。
- **`update_categories` 只复制需要修改的标注** ([#1638](https://github.com/obss/sahi/pull/1638))，在我们的测试中从 104 毫秒降到 10 毫秒。

### 👀 值得注意

- **shapely 相关的辅助功能已移除** ([#1642](https://github.com/obss/sahi/pull/1642))：`ShapelyAnnotation`、`from_shapely_annotation`、`to_shapely_annotation` 和 `sahi.utils.shapely` 模块。如果你的代码因为 SAHI 安装了 `shapely` 而导入它，现在需要自行安装。
- **少数切片后的标注框会略有不同** ([#1642](https://github.com/obss/sahi/pull/1642))，仅出现在轮廓自相交时。在我们的测试中，42,616 个标注里有 14 个。
- **同时传入已加载的模型和预设时，`predict` 会报错** ([#1612](https://github.com/obss/sahi/pull/1612))。这种情况下请将预设传给 `from_pretrained`。

### 🐛 修复

- **跳过少于 3 个点的 COCO 多边形** ([#1642](https://github.com/obss/sahi/pull/1642))，不再中断运行。
- **16 位灰度 PNG 图像重新按 EXIF 方向旋转** ([#1641](https://github.com/obss/sahi/pull/1641))。
- **上采样后 `update_categories` 给出正确的标签** ([#1638](https://github.com/obss/sahi/pull/1638))。此前重复出现的图像会被多次重新映射。
- **`min_area_ratio=0` 时会去掉不在切片内的标注** ([#1639](https://github.com/obss/sahi/pull/1639))。此前它们会以空框导出，SAHI 无法再次加载。
- **`remapping_dict` 可以只列出部分类别** ([#1630](https://github.com/obss/sahi/pull/1630))，其余类别保留原来的 id。
- **添加图像或类别后会重新计算 `Coco.stats`** ([#1631](https://github.com/obss/sahi/pull/1631))。
- **`Coco.merge` 不再修改传入的数据集** ([#1634](https://github.com/obss/sahi/pull/1634))。
- **正确读取带引号的值和空值后面的 YAML 注释** ([#1632](https://github.com/obss/sahi/pull/1632))。
- **`sahi predict` 处理文件夹时会跳过仅在名称中间含有图像扩展名的文件** ([#1633](https://github.com/obss/sahi/pull/1633))，例如 `a.tif.aux.xml`。
- **`crop_object_predictions` 会跳过空的裁剪区域** ([#1635](https://github.com/obss/sahi/pull/1635))。

### 📚 文档

- **切片推理指南介绍了预设** ([#1612](https://github.com/obss/sahi/pull/1612))以及各自适合的图像，包括英文、土耳其文和中文版本。
- **`slice_coco` 示例展示了输出参数** ([#1637](https://github.com/obss/sahi/pull/1637))。

### 🙏 致谢

感谢 [@panyapat-wongdee](https://github.com/panyapat-wongdee)、[@Ishaan3H](https://github.com/Ishaan3H)、[@M-Colley](https://github.com/M-Colley)、[@alierguney1](https://github.com/alierguney1)、[@RajChaudhary01](https://github.com/RajChaudhary01)、[@prabaljainn](https://github.com/prabaljainn)、[@UmerMustafa00](https://github.com/UmerMustafa00)、[@sinanonur](https://github.com/sinanonur) 和 [@onuralpszr](https://github.com/onuralpszr) 为此版本所做的贡献。

## 🚀 SAHI v0.18.0 发布说明

此版本去掉了三个依赖，更可靠地选择设备，在模型所在的设备上合并检测框，在 `predict` 返回时即完成导出的视频，并修复了 16 位图像、FiftyOne、错误分析、COCO 导出、导出文件名以及 YOLOv5 阈值的问题。

### ✨ 新功能

- **SAHI 不再需要 `fire`、`pyyaml` 和 `tqdm`** ([#1601](https://github.com/obss/sahi/pull/1601), [#1602](https://github.com/obss/sahi/pull/1602), [#1623](https://github.com/obss/sahi/pull/1623))。内置的小型命令行工具以相同方式读取命令行参数，内置函数负责读写 YAML 文件，内置的小型进度条显示已处理的图像或切片数量。SAHI 的依赖从 7 个减少到 4 个。

### ⚡ 性能

- **检测框合并在模型所在的设备上运行** ([#1609](https://github.com/obss/sahi/pull/1609))。模型在 `cuda:1` 上时就在 `cuda:1` 上合并，模型在 CPU 上时就在 CPU 上合并，不会启动 CUDA。使用 GPU 模型时速度和保留的检测框都不变。

### 👀 值得注意

- **`select_device` 不再修改 `CUDA_VISIBLE_DEVICES`** ([#1603](https://github.com/obss/sahi/pull/1603))。`cuda:N` 是第 N 个可见的 GPU，与 PyTorch 一致，因此在有两块 GPU 的机器上可以使用 `cuda:1`。不可用的设备会回退到 CPU 并给出警告。
- **只有后缀不同的图像会得到各自的导出文件** ([#1606](https://github.com/obss/sahi/pull/1606))。同一文件夹中有 `a.jpg` 和 `a.png` 时，第二个会导出为 `a_2`，不再覆盖第一个。
- **如果你的代码因为 SAHI 安装了 `fire`、`yaml` 或 `tqdm` 而导入它们**，现在需要自行安装。
- **"Performing prediction on N slices." 和 "Prediction time is" 现在与进度条一起输出到 stderr** ([#1623](https://github.com/obss/sahi/pull/1623))，因此在终端和 notebook 中都单独占一行。

### 🐛 修复

- **16 位灰度图像保留其灰度** ([#1627](https://github.com/obss/sahi/pull/1627))。Pillow 在转换为 RGB 时会把它们截断到 255，因此热成像、X 光等 16 位 PNG 和 TIFF 文件几乎全白，模型什么也检测不到。现在读取结果与 OpenCV 相同。
- **FiftyOne 集成可以在当前版本的 FiftyOne 上使用** ([#1604](https://github.com/obss/sahi/pull/1604))。此前 `sahi coco fiftyone`、`sahi predict-fiftyone` 和 `create_fiftyone_dataset_from_coco_file` 在创建数据集时失败。
- **类别没有 supercategory 时 `sahi coco analyse` 也能运行** ([#1605](https://github.com/obss/sahi/pull/1605))。
- **YOLOv5 模型使用每次调用传入的 `confidence_threshold`** ([#1607](https://github.com/obss/sahi/pull/1607))，不再一直使用创建模型时的阈值。
- **`sahi predict` 使用 `--dataset_json_path` 时，遇到面积为零的真实标注框不再崩溃** ([#1610](https://github.com/obss/sahi/pull/1610))。绘制时会跳过这些框，本次运行的预测结果都会保存。
- **`sahi predict` 在最后一帧后关闭视频写入器** ([#1620](https://github.com/obss/sahi/pull/1620))，因此 `predict` 返回时导出的视频就已完成。
- **设置 `ignore_negative_samples` 时，COCO 预测导出与数据集导出一致** ([#1613](https://github.com/obss/sahi/pull/1613))。两者都会跳过没有标注的图像，因此图像 id 能对应上。
- **`update_categories` 和合并 `Coco` 对象时会保留预测结果** ([#1614](https://github.com/obss/sahi/pull/1614))。类别不在新列表中的预测会被删除。
- **scikit-image 后备读取方式可以读取灰度和 RGBA 图像** ([#1615](https://github.com/obss/sahi/pull/1615))，并像主读取方式一样返回 RGB。
- **`shift_bboxes` 可以处理空的框批次** ([#1616](https://github.com/obss/sahi/pull/1616))。
- **numpy 分数会转换为 Python float** ([#1617](https://github.com/obss/sahi/pull/1617))，因此 `to_coco_predictions()` 返回的字典可以直接用于 `json.dumps`。
- **`increment_path` 会忽略上级文件夹名称中的数字** ([#1618](https://github.com/obss/sahi/pull/1618))，因此在 `exp2/` 中运行不会被当作之前的运行。
- **命令行中未知的命令和参数会指明是哪一个出错** ([#1601](https://github.com/obss/sahi/pull/1601))。

### 📚 文档

- **FiftyOne 和 CLI 页面使用正确的 `--iou_thresh` 参数** ([#1608](https://github.com/obss/sahi/pull/1608))，包括英文、土耳其文和中文版本。
- **后处理后端页面说明检测框合并跟随模型所在的设备** ([#1609](https://github.com/obss/sahi/pull/1609))。
- **SAHI 符合 REUSE 规范** ([#1625](https://github.com/obss/sahi/pull/1625))。每个文件都注明了版权和许可证，CI 会进行检查，README 中加入了 REUSE 和覆盖率徽章。

### 🧪 测试

- **测试套件已重构** ([#1619](https://github.com/obss/sahi/pull/1619))。重复的测试合并为参数表，CI 覆盖率从 79% 提高到 98%，低于 97% 时 CI 会失败。
- **贡献指南链接到测试指南** ([#1624](https://github.com/obss/sahi/pull/1624))，新测试从现有表格中的一行开始。

### 🙏 致谢

感谢 [@panyapat-wongdee](https://github.com/panyapat-wongdee)、[@gvdnikhil](https://github.com/gvdnikhil)、[@Ishaan3H](https://github.com/Ishaan3H)、[@loka0001](https://github.com/loka0001)、[@alierguney1](https://github.com/alierguney1)、[@DaniilPak](https://github.com/DaniilPak) 和 [@onuralpszr](https://github.com/onuralpszr) 为此版本所做的贡献。

## 🚀 SAHI v0.17.0 发布说明

此版本加快了文件夹推理，允许完整图像这一步以更大的尺寸运行，并修复了检测框检查、掩码中的孔洞、分割评估以及一些模型的边界情况。

### ✨ 新功能

- **完整图像这一步可以使用比切片更大的尺寸** ([#1597](https://github.com/obss/sahi/pull/1597))。向 `get_sliced_prediction` 传入 `standard_pred_image_size`，例如 1920。在 VisDrone test-dev 上使用 yolo26n 时，AP 从 6.1 提高到 7.6。

### ⚡ 性能

- **文件夹推理时，在预测当前图像的同时读取下一张图像** ([#1596](https://github.com/obss/sahi/pull/1596))。在 GPU 上用 yolo11n 处理 24 张 2400 万像素的图像时，`predict` 每张图像耗时从 175 ms 降到 123 ms，约快 30%，预测结果相同。
- **检测框检查更快** ([#1595](https://github.com/obss/sahi/pull/1595))。创建一个预测的耗时减少约 9%。

### 👀 值得注意

- **坐标颠倒、为负、为 NaN 或无穷大的检测框会报错** ([#1595](https://github.com/obss/sahi/pull/1595))，不再在之后得到错误的面积。
- **未知的 `match_metric` 会报错，不再默默使用 IOS** ([#1589](https://github.com/obss/sahi/pull/1589))，小写名称如 `"iou"` 也可以使用。
- **所有模型在每次预测时读取 `image_size`** ([#1597](https://github.com/obss/sahi/pull/1597))，因此加载后修改它也会生效。以对象形式传入的 Hugging Face 模型现在也会使用 `image_size`。

### 🐛 修复

- **合并和导出掩码时保留掩码中的孔洞** ([#1592](https://github.com/obss/sahi/pull/1592))。
- **分割评估按掩码面积而不是检测框面积划分尺寸组** ([#1591](https://github.com/obss/sahi/pull/1591))。
- **本地 RF-DETR 模型无需 `category_mapping` 即可加载** ([#1590](https://github.com/obss/sahi/pull/1590))，并保留 rfdetr 的类别名称。
- **`agg_prediction` 中最后一个预测也会得到阅读顺序编号** ([#1593](https://github.com/obss/sahi/pull/1593))。
- **`torch_to_numpy` 不再修改输入张量，并支持 uint8 图像** ([#1594](https://github.com/obss/sahi/pull/1594))。
- **扩展后的检测框保持在图像范围内** ([#1595](https://github.com/obss/sahi/pull/1595))。

### 📚 文档

- **切片推理指南说明完整图像会缩放到 `image_size`** ([#1597](https://github.com/obss/sahi/pull/1597))，包括英文、土耳其文和中文版本。

### 🙏 致谢

感谢 [@baimocn](https://github.com/baimocn)、[@panyapat-wongdee](https://github.com/panyapat-wongdee)、[@anganger](https://github.com/anganger)、[@Zephyr4772](https://github.com/Zephyr4772)、[@Egbertjing](https://github.com/Egbertjing)、[@sinanonur](https://github.com/sinanonur)、[@MohammadHijjawi97](https://github.com/MohammadHijjawi97) 和 [@onuralpszr](https://github.com/onuralpszr) 为此版本所做的贡献。

## 🚀 SAHI v0.16.0 发布说明

此版本新增支持文本提示词的 SAM 3，加快了视频读取，并修复了后处理和 Hugging Face 模型中检测框丢失或合并结果不一致的问题。

### ✨ 新功能

- **支持 SAM 3** ([#1580](https://github.com/obss/sahi/pull/1580))。设置 `model_type="sam3"` 后，SAHI 会分割与 `category_mapping` 中名称匹配的所有目标。模型指南还介绍了如何用 SAM 或 SAM 2 为 SAHI 得到的检测框生成掩码。

### ⚡ 性能

- **视频按顺序读取，不再在每一帧之前跳转** ([#1576](https://github.com/obss/sahi/pull/1576))。在一段 10 秒的 1080p 视频上快约 5 到 7 倍，读取的帧相同。
- **将 COCO 多边形转换为掩码所需的内存大幅减少** ([#1579](https://github.com/obss/sahi/pull/1579))，像素结果相同。

### 👀 值得注意

- **DETR、YOLOS 和 Table Transformer 模型可能返回更多检测结果** ([#1570](https://github.com/obss/sahi/pull/1570))。当“无目标”类别分数更高时，高于置信度阈值的检测结果也会保留，与 Hugging Face 相同。
- **NMM 会合并分数相同的重叠框** ([#1572](https://github.com/obss/sahi/pull/1572))。之前两个框会作为单独的预测返回。
- **使用 IOU 指标的 NMS 在 GPU 机器和 CPU 上保留相同的框** ([#1573](https://github.com/obss/sahi/pull/1573))。
- **切片大小为负数时会报错，不再无限运行** ([#1583](https://github.com/obss/sahi/pull/1583))。

### 🐛 修复

- **Greedy NMM 会合并所有已匹配的框** ([#1578](https://github.com/obss/sahi/pull/1578))，合并后的框和掩码不再偏小。
- **匹配阈值为零时，Greedy NMM 会保留面积为零的框** ([#1569](https://github.com/obss/sahi/pull/1569))。
- **在 transformers 5 上，`image_size` 适用于所有 Hugging Face 检测模型** ([#1582](https://github.com/obss/sahi/pull/1582))，D-FINE 也会得到所需的正方形输入。
- **RF-DETR 预测可以从使用字符串键的 `category_mapping` 中获取名称** ([#1577](https://github.com/obss/sahi/pull/1577))。
- **将 COCO 框裁剪到图像范围内时，不再因裁剪后为空的标注而失败** ([#1571](https://github.com/obss/sahi/pull/1571))。

### 📚 文档

- **SAM 3 文档新增土耳其语和中文版本** ([#1585](https://github.com/obss/sahi/pull/1585))。
- **切片推理指南新增批大小提示** ([#1574](https://github.com/obss/sahi/pull/1574))。

### 🧹 维护

- **移除了重复的慢速测试** ([#1581](https://github.com/obss/sahi/pull/1581))，CLI 检查改为并行运行 ([#1567](https://github.com/obss/sahi/pull/1567))。

## 🚀 SAHI v0.15.0 发布说明

此版本让切片推理更快，为 Ultralytics 模型增加了 FP16 和编译选项，从核心安装中移除了三个依赖，并修复了 COCO、YOLO 导出、切片和 Hugging Face 模型中的许多问题。

### ⚡ 性能

- **Ultralytics 模型新增 FP16 和编译选项** ([#1539](https://github.com/obss/sahi/pull/1539))。在 NVIDIA GPU 上设置 `half=True` 和 `compile=True` 后，检测切片会直接在 GPU 上裁剪并按批运行。在 48 MP 图像上比 0.14.2 快约 3 倍，检测结果相同。
- **默认设置下切片推理更快** ([#1532](https://github.com/obss/sahi/pull/1532))，比 0.14.2 快约 1.6 倍，结果相同。
- **自动后端选择 torchvision 时，小规模输入的 Greedy NMM 和 IOS NMS 改用 numba 运行** ([#1549](https://github.com/obss/sahi/pull/1549))。结合 [#1532](https://github.com/obss/sahi/pull/1532)，在 GPU 机器上默认的合并步骤最多比 0.14.2 快 11 倍。
- **掩码平移改为向量化实现** ([#1547](https://github.com/obss/sahi/pull/1547))，最多快 10 倍，并且可以处理没有掩码的切片。
- **`predict` 只把每张图像读取一次为数组** ([#1559](https://github.com/obss/sahi/pull/1559))，在 48 MP 图像上峰值内存减少约 300 到 400 MB。
- **使用 `ignore_negative_samples` 时，`slice_coco` 不再写出被排除的切片** ([#1548](https://github.com/obss/sahi/pull/1548))。

### 👀 值得注意

- **安装 SAHI 时不再安装 `click`、`requests` 和 `matplotlib`** ([#1557](https://github.com/obss/sahi/pull/1557))。只有 `sahi coco analyse` 需要 matplotlib，可以通过 `pip install "sahi[plot]"` 安装，`sahi[all]` 也包含它。
- **需要 Pillow 10.0 或更新版本** ([#1561](https://github.com/obss/sahi/pull/1561))。旧版本在读取图像时本来就会失败。
- **D-FINE、RF-DETR、DAB-DETR、LW-DETR、DEIMv2 和 PP-DocLayout 模型使用 sigmoid 分数** ([#1550](https://github.com/obss/sahi/pull/1550))，与 Hugging Face 相同。它们现在返回与 Hugging Face 后处理相同的框，而不是许多额外的低质量框。
- **`get_sliced_prediction` 会在切片前拒绝未知的 `postprocess_type`，以及为负数或不小于 1.0 的重叠比例** ([#1555](https://github.com/obss/sahi/pull/1555))。
- **当预测的 id 在 `category_remapping` 中没有对应的键时，会给出清楚的错误** ([#1554](https://github.com/obss/sahi/pull/1554))。

### 🐛 修复

- **YOLO 导出的两个划分都使用 data yaml 中的类别名** ([#1551](https://github.com/obss/sahi/pull/1551))，因此验证集标签指向正确的类别。
- **文件名主干相同的图像会得到各自的 YOLO 标签文件** ([#1552](https://github.com/obss/sahi/pull/1552))。
- **CocoVid 的实例 id 在不同视频之间保持唯一，并且每次读取都相同** ([#1553](https://github.com/obss/sahi/pull/1553))。
- **划分和复制后的 Coco 对象会保留导出设置** ([#1544](https://github.com/obss/sahi/pull/1544))。
- **COCO 划分统计会保留没有实例的类别，并给出有限的最小值** ([#1546](https://github.com/obss/sahi/pull/1546))。
- **将 COCO 框裁剪到图像范围内时保留亚像素坐标** ([#1543](https://github.com/obss/sahi/pull/1543))。
- **第一个 COCO 字典没有标注时也能合并** ([#1538](https://github.com/obss/sahi/pull/1538))。
- **扩展边界框时保留其切片偏移** ([#1556](https://github.com/obss/sahi/pull/1556))。
- **宽或高只有一个像素的掩码预测会被保留** ([#1531](https://github.com/obss/sahi/pull/1531))，单行和单列掩码保持二维 ([#1545](https://github.com/obss/sahi/pull/1545))。
- **`predict` 按图像相对于源文件夹的路径命名导出文件** ([#1533](https://github.com/obss/sahi/pull/1533))，图像之间不再互相覆盖。
- **文件夹名称重复时，`list_files_recursively` 保留完整的相对路径** ([#1541](https://github.com/obss/sahi/pull/1541))。
- **`read_large_image` 中的 scikit-image 后备方案重新可用** ([#1540](https://github.com/obss/sahi/pull/1540))。
- **CMYK 图像和只在 XMP 中设置旋转的图像，读取结果与 Pillow 相同** ([#1560](https://github.com/obss/sahi/pull/1560))。

### 📚 文档

- **修正了与代码不一致的文档** ([#1554](https://github.com/obss/sahi/pull/1554))：`category_remapping` 的键、自动切片系数范围以及预测的返回类型。
- **README 布局更清晰，并增加了快速开始示例** ([#1537](https://github.com/obss/sahi/pull/1537))。

### 🧹 维护

- **CI 同时在 OpenCV 4 和 OpenCV 5 上运行测试** ([#1558](https://github.com/obss/sahi/pull/1558))，最慢的任务耗时约为之前的一半 ([#1562](https://github.com/obss/sahi/pull/1562))。
- **类型检查从 mypy 改为 ty** ([#1536](https://github.com/obss/sahi/pull/1536))，git hooks 改用 prek 运行 ([#1535](https://github.com/obss/sahi/pull/1535))。

## 🚀 SAHI v0.14.2 发布说明

此次补丁版本修复了 NMM 丢失框、多边形与掩码转换，以及 COCO 评估和误差分析脚本中的类别顺序问题。

### 🐛 修复

- **NMM 会合并只通过其他框间接匹配的框** ([#1524](https://github.com/obss/sahi/pull/1524))，而不是丢弃它们。Greedy NMM 的结果不变。
- **COCO 分割保留亚像素多边形坐标** ([#1525](https://github.com/obss/sahi/pull/1525))，切片后多边形与其框保持一致。
- **掩码多边形沿像素边缘生成** ([#1526](https://github.com/obss/sahi/pull/1526))，COCO 多边形转回掩码的方式与 pycocotools 相同。
- **分类别 AP 按排序后的 id 匹配类别** ([#1527](https://github.com/obss/sahi/pull/1527))，因此数据集文件中类别的顺序不再影响结果。
- **COCO 误差分析按类别位置而不是 id 索引精度** ([#1528](https://github.com/obss/sahi/pull/1528))，因此类别 id 不是 0、1、2 等连续数字时也能得到正确的图。

### 🧹 维护

- **`get_subsampled_coco` 和 `get_upsampled_coco` 共用同一个类别检查** ([#1529](https://github.com/obss/sahi/pull/1529))，结果不变。

## 🚀 SAHI v0.14.1 发布说明

此次补丁版本修复了 COCO 加载与导出、图像读取、torchvision 与 Ultralytics 掩码、视频输入以及 Windows 路径中的问题，并加快了 `create_coco_dict`。

### 🐛 修复

- **超出图像范围的框在裁剪到图像内后方向保持正确** ([#1507](https://github.com/obss/sahi/pull/1507))。
- **将 COCO 标注裁剪到图像内时会保留多边形** ([#1509](https://github.com/obss/sahi/pull/1509))，而不是变成矩形框。
- **重映射类别 id 时不再修改传入的 COCO 字典** ([#1514](https://github.com/obss/sahi/pull/1514))，因此可以再次加载。
- **`Coco.from_coco_dict_or_path` 在 `use_threads=True` 时会加载每张图像** ([#1511](https://github.com/obss/sahi/pull/1511))，并且只等待自己创建的线程。
- **COCO 评估脚本以 UTF-8 读取文件** ([#1510](https://github.com/obss/sahi/pull/1510))。
- **YOLO 导出写入的类别 id 与 data yaml 中的名称一致** ([#1518](https://github.com/obss/sahi/pull/1518))。类别 id 现在是每个类别在 `names` 中的位置，因此 id 不从 0 开始的 COCO 文件也能正确导出。
- **无法创建符号链接时，YOLO 导出会复制图像** ([#1519](https://github.com/obss/sahi/pull/1519))，大多数 Windows 账户就是这种情况。
- **其他模式的已打开图像和数组会转换为 RGB** ([#1513](https://github.com/obss/sahi/pull/1513))，与图像路径的处理方式一致。
- **`image_size` 是 torchvision 模型输入的长边** ([#1515](https://github.com/obss/sahi/pull/1515))。非正方形图像之前被缩放得比设定的更小，因此相同 `image_size` 下可能检测到更多目标。
- **Ultralytics 掩码与其框对齐** ([#1516](https://github.com/obss/sahi/pull/1516))，缩放前先去掉 letterbox 的填充部分。
- **`predict` 会把 `.wmv` 文件和大写扩展名的视频文件名当作视频读取** ([#1517](https://github.com/obss/sahi/pull/1517))。
- **名称中含有点或方括号时，`increment_path` 仍为每次运行创建独立的文件夹** ([#1512](https://github.com/obss/sahi/pull/1512))。
- **在 Windows 上可以读写非 ASCII 路径下的图像** ([#1520](https://github.com/obss/sahi/pull/1520))。

### ⚡ 性能

- **`create_coco_dict` 一次性批量计算所有标注的边界框** ([#1506](https://github.com/obss/sahi/pull/1506))，输出与之前相同。

### 📚 文档

- **中文站点配置与英文站点保持一致** ([#1521](https://github.com/obss/sahi/pull/1521))。

## 🚀 SAHI v0.14.0 发布说明

此次版本将测试、文档和示例切换到 YOLO26，YOLOE 默认使用 YOLOE-26，修复了 YOLOE、YOLO-World、torchvision、Hugging Face 和 mmdet 封装、下载以及脚本中的多个问题，并在输出不变的前提下加快了 COCO 切片和掩码绘制。

### 💥 不兼容变更

- **未指定 `model_path` 时，YOLOE 加载 `yoloe-26s-seg.pt`** ([#1499](https://github.com/obss/sahi/pull/1499))，而不是 `yoloe-11s-seg.pt`。如需继续使用 YOLOE-11，请传入 `model_path`。
- **移除了 `hugging_face_universal_segmentation` 模型类型** ([#1498](https://github.com/obss/sahi/pull/1498))。它没有对应的模块，调用时总是报 `ModuleNotFoundError`。这些模型请使用 `huggingface_segmentation`。

### 🐛 修复

- **YOLOE 和 YOLO-World 的预测结果使用 `set_classes` 设置的类别名称** ([#1499](https://github.com/obss/sahi/pull/1499))，而不是 `'0'`、`'1'` 等。传入的 `category_mapping` 仍会保留。
- **`model_type="yolo-world"` 可以正常加载** ([#1498](https://github.com/obss/sahi/pull/1498))。注册的类名拼写错误，导致总是报 `AttributeError`。
- **torchvision 封装会保留批次中的每张图像** ([#1502](https://github.com/obss/sahi/pull/1502))，并使用各自的偏移量和完整尺寸，而不是只保留最后一张。
- **Hugging Face 全景分割的批次输出与切片保持对应** ([#1502](https://github.com/obss/sahi/pull/1502))。没有分割结果的图像会被丢弃，导致其后的预测使用了错误的切片位置。
- **mmdet 推理不再有会引发 `NameError` 的代码路径** ([#1502](https://github.com/obss/sahi/pull/1502))。
- **`python -m sahi.scripts.slice_coco` 可以正常运行** ([#1501](https://github.com/obss/sahi/pull/1501))。它把内置的 `slice` 而不是 `slicer` 传给了 Fire。
- **`predict` 会累加每张图像的导出时间** ([#1501](https://github.com/obss/sahi/pull/1501))，而不是只保留最后一张，并且在没有图像且 `verbose=2` 时不再报 `KeyError`。
- **`predict_fiftyone` 会统计切片预测的预测时间** ([#1501](https://github.com/obss/sahi/pull/1501))。
- **`sahi env` 会显示 pillow 和所有已安装的 OpenCV 发行版** ([#1501](https://github.com/obss/sahi/pull/1501))，并且不再列出 sahi 未使用的 tensorflow。
- **下载会先写入临时文件** ([#1495](https://github.com/obss/sahi/pull/1495)、[#1504](https://github.com/obss/sahi/pull/1504))，因此中断的下载不会留下之后会被加载的损坏模型文件。YOLOv5 notebook 使用的 YOLOv5 辅助函数现在也使用同一套下载代码。

### ⚡ 性能

以下改进的输出与之前完全相同 ([#1503](https://github.com/obss/sahi/pull/1503))。

| 基准测试 | v0.13.1 | v0.14.0 |
| --- | --- | --- |
| 在 50 张 VisDrone 图像上运行 `slice_coco`，共 6493 个切片标注 | 1.48 秒 | 0.92 秒 |
| 在 4K 图像上绘制 80 个掩码 | 2.09 秒 | 0.15 秒 |
| 在 OpenCV `vtest.avi` 视频的 100 帧上绘制掩码 | 1.20 秒 | 0.12 秒 |

- **切片时每个标注的边界框和面积在每张图像上只计算一次**，而不是每个切片计算一次。
- **掩码绘制只混合每个掩码覆盖的区域**，而不是整张图像。
- **切片预测和 `SliceImageResult` 索引不再在每次访问时重建切片列表**，并且 `predict` 对每张图像只转换一次数组供所有导出使用。

### 🧹 维护与 CI

- **测试和 CI 命令使用 YOLO26** ([#1496](https://github.com/obss/sahi/pull/1496))，覆盖检测、分割、OBB 和 ONNX 导出。
- **CI 安装 CPU 版 torch** ([#1494](https://github.com/obss/sahi/pull/1494))，使 CI 缓存缩小到原来的约三分之一。
- **移除了 `from __future__ import annotations`** ([#1500](https://github.com/obss/sahi/pull/1500))，因为最低版本已是 Python 3.10，并通过 ruff 防止它再次出现。

### 📚 文档

- **README、文档和示例使用 YOLO26** ([#1497](https://github.com/obss/sahi/pull/1497))，涵盖英文、土耳其文和中文，Ultralytics notebook 默认在 CPU 上运行。
- **YOLOE 文档和 notebook 使用 YOLOE-26** ([#1499](https://github.com/obss/sahi/pull/1499))，并说明只有 `-pf` 模型无需提示即可检测目标。

## 🚀 SAHI v0.13.1 发布说明

此补丁版本新增了对 Python 3.15 的支持。

### 📦 构建

- **支持 Python 3.15，并已加入 CI 测试** ([#1492](https://github.com/obss/sahi/pull/1492))。sahi 核心功能可以在 3.15 上安装和运行。torch 2.15.0 和 torchvision 0.29.2 是首批提供 Python 3.15 wheel 的版本，因此在 3.15 上安装 `torch` 或 `torchvision` 扩展时会选择这些版本或更新版本。
- **在 Python 3.15 上，`onnx` 扩展暂不安装 onnxruntime** ([#1492](https://github.com/obss/sahi/pull/1492))，直到 onnxruntime 提供对应的 wheel。

## 🚀 SAHI v0.13.0 发布说明

此次版本不再支持 Python 3.8 和 3.9，所有支持的 Python 版本的 torch 最低版本均提升至 2.13.0，并修复了切片、COCO 处理、shapely 标注和图像归一化中的七个问题。

### 💥 不兼容变更

- **需要 Python 3.10 或更高版本** ([#1485](https://github.com/obss/sahi/pull/1485))。Python 3.8 和 3.9 已停止维护，torch 也不再为它们提供 wheel。旧版本 Python 会继续安装 sahi 0.12.8。
- **`torch` 扩展需要 torch 2.13.0 或更高版本，`torchvision` 扩展需要 torchvision 0.28.0 或更高版本** ([#1485](https://github.com/obss/sahi/pull/1485)、[#1488](https://github.com/obss/sahi/pull/1488))，消除了由旧的 Python 3.8 和 3.9 版本锁定引起的 torch 安全警告。

### 🐛 修复

- **`shift_masks` 会把掩码像素移动到完整图像中的正确位置** ([#1471](https://github.com/obss/sahi/pull/1471))。此前它把布尔掩码的每一行当作多边形读取，导致平移后的掩码错误。
- **COCO 标注保留 `iscrowd` 标记** ([#1472](https://github.com/obss/sahi/pull/1472))，在加载、裁剪和导出时不再总是写为 0。
- **切片时跳过面积为 0 的标注** ([#1473](https://github.com/obss/sahi/pull/1473))，不再因 `ZeroDivisionError` 中断。
- **`get_subsampled_coco` 可以按类别 0 过滤** ([#1479](https://github.com/obss/sahi/pull/1479))。此前 `category_id=0` 被当作未指定类别，导致所有类别都被子采样。
- **YOLO 导出只替换标签路径中的图像后缀** ([#1480](https://github.com/obss/sahi/pull/1480))，因此包含该后缀的文件夹或文件名（例如 `export.jpg/` 或 `photo.jpg.backup.jpg`）会保持原名。
- **由多个多边形组成的标注可以正常简化和缓冲** ([#1481](https://github.com/obss/sahi/pull/1481))，不再抛出 `ValueError`。
- **`normalize_numpy_image` 对全黑图像返回 0** ([#1482](https://github.com/obss/sahi/pull/1482))，不再返回 NaN。
- **缓冲标注时不再出现 shapely 参数弃用警告** ([#1489](https://github.com/obss/sahi/pull/1489))。

### 🧹 维护与 CI

- **CI 继续测试支持的最低 torch 和 torchvision 版本** ([#1491](https://github.com/obss/sahi/pull/1491))。Dependabot 不再更新它们在 CI 中的锁定版本，这些版本只会在提高最低版本时一起调整。
- **CI 测试 Python 3.10 到 3.14** ([#1485](https://github.com/obss/sahi/pull/1485))。

### 📚 文档

- **测试指南与当前的测试套件和 CI 保持一致** ([#1488](https://github.com/obss/sahi/pull/1488))，所有语言的贡献指南都推荐使用 Python 3.12 进行开发。

## 🚀 SAHI v0.12.8 发布说明

此补丁版本新增了 LibreYOLO 检测后端，修复了 COCO 类别重映射、切片、掩码转换和框合并中的七个问题，并加快了布尔掩码的生成速度。

### ✨ 新功能

- **LibreYOLO 检测后端** ([#1425](https://github.com/obss/sahi/pull/1425))。使用 `pip install libreyolo` 安装后，通过 `model_type="libreyolo"` 加载 MIT 许可的 LibreYOLO 模型。它复用 Ultralytics 封装，所有语言的模型指南都已包含它 ([#1467](https://github.com/obss/sahi/pull/1467))。

### 🐛 修复

- **与切片边界相接的切片标注会被保留** ([#1462](https://github.com/obss/sahi/pull/1462))。当多边形的边恰好落在切片边界上时，交集会同时包含多边形和线段，标注会因面积为 0 而被丢弃。现在会保留其中的多边形部分。
- **NMM 会合并重叠度恰好等于匹配阈值的框** ([#1464](https://github.com/obss/sahi/pull/1464))。这些框此前会被保留框占用但不会被合并，因此会从输出中消失，保留框也不会扩大。
- **`get_bool_mask_from_coco_segmentation` 返回布尔数组** ([#1463](https://github.com/obss/sahi/pull/1463))。此前返回的是 float64 画布，因此 `Mask.bool_mask` 无法用于图像索引。
- **类别重映射对每个 id 只映射一次** ([#1465](https://github.com/obss/sahi/pull/1465))。使用 `remapping_dict={0: 1, 1: 2}` 时，两个类别都会变成 id 2，加载时会抛出 `KeyError`。
- **子采样、上采样、按面积过滤和裁剪 bbox 后的 Coco 对象保留正确的类别** ([#1466](https://github.com/obss/sahi/pull/1466))。此前它们会对已经重映射的 id 再次应用 `remapping_dict`，`clip_bboxes_to_img_dims=True` 也会受到影响。
- **类别感知的 NMM 和 greedy NMM 可以处理没有检测结果的图像** ([#1470](https://github.com/obss/sahi/pull/1470))，不再抛出 `AttributeError`。
- **`fix_shift_amount_list` 和 `fix_full_shape_list` 接受空列表** ([#1459](https://github.com/obss/sahi/pull/1459))，不再抛出 `IndexError`。

### ⚡ 性能

- **从 COCO 多边形生成布尔掩码的速度提升约 8 倍** ([#1463](https://github.com/obss/sahi/pull/1463))。掩码现在绘制在 uint8 画布上而不是 float64 画布上，在 Intel Core i7-13850HX 上生成一张 1080p 掩码的时间从 1.03 ms 降至 0.13 ms，内存占用减少到八分之一。

### 📚 文档

- **中文和土耳其语文档再次与英文文档保持一致** ([#1461](https://github.com/obss/sahi/pull/1461))。
- **RT-DETR 指南使用该后端实际加载的 Ultralytics 权重** ([#1467](https://github.com/obss/sahi/pull/1467))，`coco slice` 的 CLI 文档不再列出它并不支持的 `--backend` 选项 ([#1460](https://github.com/obss/sahi/pull/1460))。

## 🚀 SAHI v0.12.7 发布说明

此补丁版本为 COCO 评估新增了可选的 ultrafast-pycocotools 后端，修复了 COCO 和视频工具中的四处崩溃与计数错误，提升了后处理和切片预测的速度，并将 Python 3.10 及以上版本的 torch 最低版本提高到 2.13.0。

### ✨ 新功能

- **`sahi coco evaluate` 可以使用 ultrafast-pycocotools 运行** ([#1452](https://github.com/obss/sahi/pull/1452))。使用 `pip install "sahi[ultrafast]"` 安装后，在命令行中传入 `--backend ultrafast`，或在 `sahi.scripts.coco_evaluation.evaluate` 中传入 `backend="ultrafast"`。默认后端仍为 pycocotools，测试会检查两个后端在 bbox 和 segm 上返回相同的结果 ([#1457](https://github.com/obss/sahi/pull/1457))。

### 🐛 修复

- **COCO 评估支持以列表形式传入 IoU 阈值** ([#1452](https://github.com/obss/sahi/pull/1452))。此前以列表形式传入 `iou_thrs` 时，汇总步骤会因 NumPy 的 "nonzero on 0d arrays" 错误而中断。现在阈值始终以数组形式保存。
- **视频预测正确计算跳过的帧** ([#1449](https://github.com/obss/sahi/pull/1449))。此前进度条总数只在显示可视化时才考虑 `frame_skip_interval`，导出视频使用的是 `fps / frame_skip_interval` 而不是 `fps / (frame_skip_interval + 1)`，因此播放速度比源视频快。
- **`remove_invalid_coco_results` 会跳过不是四个值的 bbox** ([#1455](https://github.com/obss/sahi/pull/1455))，不再抛出 `IndexError`。
- **`get_coco_segmentation_from_obb_points` 对空输入返回空列表** ([#1456](https://github.com/obss/sahi/pull/1456))，不再抛出 `IndexError`。

### ⚡ 性能

- **边界框分散时，NMS 和贪婪 NMM 重新使用存储对路径** ([#1443](https://github.com/obss/sahi/pull/1443))。自 `0.12.5` 起，它们总是按需从 STRtree 读取行，而在边界框分散时这比存储对列表更慢。现在它们会像 NMM 一样根据拥挤程度选择路径，输出不变。
- **流式后处理会移除已处理完的边界框** ([#1426](https://github.com/obss/sahi/pull/1426))。已确定的边界框会从后续的 STRtree 查询中移除，因此拥挤输入所查询的树会随着循环运行不断缩小。
- **切片预测只解码一次源图像** ([#1445](https://github.com/obss/sahi/pull/1445))。`get_sliced_prediction` 此前会解码文件四次，现在复用切片时已有的解码结果。
- **`slice_image` 的峰值内存更低** ([#1421](https://github.com/obss/sahi/pull/1421))。本地文件直接通过 OpenCV 解码为 NumPy 数组，不再经过 Pillow；`read_image_size` 从文件头读取尺寸，无需解码图像。16 位文件以及其他 OpenCV 无法处理的文件仍像以前一样走 Pillow 路径。

### 📦 构建

- **Python 3.10 及以上版本的 torch 最低版本为 2.13.0** ([#1440](https://github.com/obss/sahi/pull/1440))，Python 3.9 为 2.8.0，Python 3.8 为 2.4.1，均为各版本仍提供 wheel 的最新 torch。
- **开发环境安装会选择与机器匹配的 torch 构建** ([#1446](https://github.com/obss/sahi/pull/1446))，CUDA 或 CPU，而不再总是 CPU。
- **CI 测试 Python 3.13 和 3.14** ([#1433](https://github.com/obss/sahi/pull/1433))。

### 📚 文档

- **文档中的命令、默认值和示例与代码一致** ([#1427](https://github.com/obss/sahi/pull/1427), [#1452](https://github.com/obss/sahi/pull/1452))。其中包括 `coco evaluate` 的选项，现在列出的是 `--type segm`、`--max_detections` 和 `--backend`。
- **快速入门以一次预测结束，页面带有下一页链接，API 参数以表格展示** ([#1428](https://github.com/obss/sahi/pull/1428), [#1429](https://github.com/obss/sahi/pull/1429))。
- **文档指向实际发布的网站并提供 markdown** ([#1431](https://github.com/obss/sahi/pull/1431))，演示链接在 GitHub 之外也能打开 ([#1435](https://github.com/obss/sahi/pull/1435))。
- **新增一个测量批量切片推理速度的 notebook** ([#1447](https://github.com/obss/sahi/pull/1447))，在运行它的机器上测量，并检查批处理不会改变检测结果。
- **README 安装示例使用 CUDA 13.0 上的 torch 2.13.0。**
- **常规清理** ([#1430](https://github.com/obss/sahi/pull/1430), [#1436](https://github.com/obss/sahi/pull/1436), [#1441](https://github.com/obss/sahi/pull/1441), [#1442](https://github.com/obss/sahi/pull/1442), [#1444](https://github.com/obss/sahi/pull/1444))：清除 notebook 输出，修复 autoref 警告和失效链接，统一标点。

## 🚀 SAHI v0.12.6 发布说明

此补丁版本包含一项性能修复。NMM 后处理不再随着合并组变大而变慢，而拥挤场景正好会产生这种形状的合并组。

### ⚡ 性能

- **NMM 不再重复扫描已经填好的合并列表** ([#1422](https://github.com/obss/sahi/pull/1422))。此前每个候选框都要先在已合并到当前保留框的 Python 列表中查找一遍，然后才去检查 `merge_to_keep` 数组。这次查找的开销与组内已有边界框的数量成正比，而拥挤场景最终只会形成少数几个非常大的组，因此几乎每个候选框都要付出这份开销。边界框被追加到合并列表和被记录进 `merge_to_keep` 是同一步完成的，所以仅凭数组查找就已经能得出结论，列表查找只是重复了一遍。移除它不会改变任何一个分组，并把合并记账的复杂度从与组大小成二次关系降为线性。稠密路径、存储对路径和流式路径共用这段记账逻辑，因此三者都会受益，numba 后端也通过稠密路径继承了该改动。

![拥挤场景下 NMM 合并耗时的优化前后对比](https://raw.githubusercontent.com/obss/sahi/main/resources/nmm-crowded-speedup.png)

在密集布局上使用 `IOS / 0.3` 运行 NMM：

| 边界框数量 | 优化前 | 优化后 | 加速比 |
| ---------: | -----: | -----: | -----: |
| 2000 | 324 ms | 199 ms | 1.6x |
| 5000 | 2132 ms | 896 ms | 2.4x |
| 10000 | 13303 ms | 3531 ms | 3.8x |
| 20000 | 80153 ms | 14625 ms | 5.5x |
| 33337 | 297170 ms | 48926 ms | 6.1x |

### 📚 文档

- **中文文档已覆盖 `0.12.5`** ([#1423](https://github.com/obss/sahi/pull/1423))。

## 🚀 SAHI v0.12.5 发布说明

此补丁版本完成了从 `0.12.2` 开始的后处理内存优化工作。此前的优化后来被发现只在边界框
较为分散时有效；本版本还修复了测试过程中发现的两个正确性问题。

### 🐛 修复

- **后处理内存占用不再受边界框密集程度影响**
  ([#1417](https://github.com/obss/sahi/pull/1417))。通过为每对相交的边界框存储一条记录来避免
  `N x N` 重叠矩阵，只能在边界框较为分散时节省内存。当边界框大量重叠时，几乎每个边界框都与
  其他边界框相交，相交对数量会接近 `N^2`，所存列表的开销也会接近它所取代的矩阵；而这恰好是
  切片推理在拥挤场景和小目标图像中产生的布局。合并循环每次只读取一行匹配项，NMS 和 greedy NMM
  也只会读取保留下来的边界框所对应的行，因此现在会按需从 STRtree 查询这些行。无论边界框如何布局，
  峰值内存都限制在 `O(N + max_degree)`。NMM 会为每个边界框而不只是保留框读取一行，因此在预计
  相交对列表不会过大时仍会保留该列表。
- **非正数 `match_threshold` 不再构建度量矩阵**
  ([#1417](https://github.com/obss/sahi/pull/1417))。两种度量值都非负，因此每一对边界框都满足
  `metric >= 0`，邻接关系就是完全图。稠密路径此前仍会计算所有重叠度来得出这一结果，导致这个本来
  不需要任何重叠计算的配置反而开销最大，并在 25000 个边界框时重现了
  [#1374](https://github.com/obss/sahi/issues/1374) 中的内存不足问题。现在仅根据分数顺序即可得出结果。
- **NMM 不再将保留框合并到自身** ([#1416](https://github.com/obss/sahi/pull/1416))。
  此前通过让保留框的 `merge_to_keep` 条目保持为 `-1` 来标记它，但 `-1` 同时也用于标记尚未被认领的
  边界框，因此稍后处理的边界框可能会认领一个保留框，并将其加入合并列表。当重复框的分数相同时，
  这会使保留框出现在自身的合并列表中，同一个索引既能作为保留框访问，又能作为被合并框访问。
  现在保留框会指向自身，使其无法再被认领，同时不改变其他结果。
- **零面积边界框不再触发除零警告** ([#1416](https://github.com/obss/sahi/pull/1416))。
  此前度量计算会对每一对边界框执行 `inter / denom`，之后才丢弃无效条目，因此退化边界框会产生
  `RuntimeWarning`。现在会屏蔽除法运算，而不是事后屏蔽结果。

### ⚡ 性能

在密集和分散布局上使用 `IOS / 0.3` 进行后处理：

| 布局 | 边界框数量 | NMS 优化前 | NMS 优化后 | 优化前峰值内存 | 优化后峰值内存 |
| ---- | ---------: | ---------: | ---------: | -------------: | -------------: |
| 密集 | 33337 | 47180 ms | 135 ms | 3416 MB | 4 MB |
| 密集 | 20000 | 15931 ms | 57 ms | 1232 MB | 2 MB |
| 密集 | 10000 | 2717 ms | 25 ms | 311 MB | 1 MB |
| 分散 | 33336 | 539 ms | 188 ms | 65 MB | 4 MB |

- **numba 后端根据边界框密度选择执行路径**
  ([#1418](https://github.com/obss/sahi/pull/1418))。其 NMS 和 greedy NMM 循环此前无论输入如何，
  都会执行穷举式成对扫描。如果只按预测结果数量选择路径，会使拥挤场景的性能倒退，因为 JIT 循环会
  跳过已抑制的候选框，即使输入规模很大也仍有竞争力。因此现在根据邻居数量进行选择，并通过对边界框
  采样来估算该数量。此外，分数排序此前使用本身具有二次复杂度的插入排序，现在改为与其他后端相同的
  `lexsort`，包括分数相同时也能生成完全一致的顺序。

| 每个边界框的平均邻居数（20000 个边界框） | NMS 优化前 | NMS 优化后 | greedy NMM 优化前 | greedy NMM 优化后 |
| ---------------------------------------: | ---------: | ---------: | ----------------: | ----------------: |
| 0.0 | 909 ms | 43 ms | 842 ms | 89 ms |
| 0.8 | 781 ms | 52 ms | 757 ms | 84 ms |
| 5.1 | 495 ms | 118 ms | 479 ms | 151 ms |
| 20.1 | 241 ms | 146 ms | 236 ms | 148 ms |
| 78.9 | 141 ms | 73 ms | 143 ms | 71 ms |

## 🚀 SAHI v0.12.4 发布说明

此补丁版本修复了 `sahi` 命令行界面的问题：在没有预先安装 `matplotlib` 的环境中，该界面此前
无法使用。

### 🐛 修复

- **`matplotlib` 现已声明为依赖项** ([#1414](https://github.com/obss/sahi/pull/1414))。
  `sahi.cli` 会导入 `sahi.scripts.coco_error_analysis`，后者又会在模块级导入 `matplotlib`，
  但 `[project].dependencies` 和所有可选依赖中此前都没有列出 `matplotlib`。由于采用立即导入，
  在全新环境中所有 `sahi` 命令都会失败，包括 `sahi version` 等与绘图无关的命令。这个问题一直
  没有被发现，是因为典型环境通常会随其他软件包一同安装 `matplotlib`。

## 🚀 SAHI v0.12.3 发布说明

此补丁版本启用了 Apple Silicon GPU、增加了土耳其语文档，并清理了自 `0.12.2` 以来积累的
CI 维护事项。

### 🐛 修复

- **设备选择和后处理现在可以检测 Apple MPS**
  ([#1408](https://github.com/obss/sahi/pull/1408))。`select_device()` 此前只检测 CUDA，
  因此即使 Metal 后端可用，macOS 用户也会回退到 CPU。自动选择顺序现在为 CUDA → MPS → CPU；
  当任一 GPU 可用时，都会选择 `torchvision` 后处理后端。检测通过
  `torch.backends.mps.is_available()` 完成；所有受支持的 torch 版本都提供该方法，并且在非
  Apple 构建上会返回 `False`。
- **将 `threading.currentThread()` 替换为 `current_thread()`**
  ([#1392](https://github.com/obss/sahi/pull/1392))，消除了较新 Python 版本中的
  `DeprecationWarning`。

### 📚 文档

- 新增文档的**土耳其语翻译**，并提供与其匹配的构建步骤和 `zensical` 配置
  ([#1401](https://github.com/obss/sahi/pull/1401)、
  [#1402](https://github.com/obss/sahi/pull/1402)、
  [#1404](https://github.com/obss/sahi/pull/1404))。
- 修正多语言子路径链接 ([#1403](https://github.com/obss/sahi/pull/1403))。
- 后端文档现在同时列出 MPS 和 CUDA ([#1410](https://github.com/obss/sahi/pull/1410))。

### 🧹 维护与 CI

- 新增设备选择和后处理后端解析测试 ([#1409](https://github.com/obss/sahi/pull/1409))。
- 将 `astral-sh/setup-uv` 从 8.3.2 升级到 9.0.0
  ([#1399](https://github.com/obss/sahi/pull/1399))，将 `actions/setup-python` 从 6.3.0
  升级到 7.0.0 ([#1400](https://github.com/obss/sahi/pull/1400))，并将
  `actions/checkout` 从 7.0.0 升级到 7.0.1
  ([#1398](https://github.com/obss/sahi/pull/1398))。
- 将 `twine` 的版本要求放宽到 `>=5.1.1,<8.0.0`
  ([#1406](https://github.com/obss/sahi/pull/1406))。

### ⚡ 性能

在 Apple M2 Pro 上使用 `IOU` 度量进行 NMS，取 5 次运行中的最佳成绩：

| 边界框数量 | numpy | numba | torchvision (MPS) |
| ---------: | ----: | ----: | ----------------: |
| 100 | 0.14 ms | 0.02 ms | 1.44 ms |
| 500 | 1.53 ms | 0.36 ms | 1.42 ms |
| 1000 | 5.46 ms | 1.40 ms | 1.45 ms |
| 5000 | 81.37 ms | 34.16 ms | 4.05 ms |
| 20000 | 1237.70 ms | 462.56 ms | 11.75 ms |

当边界框数量少于约 500 个时，`numba` 仍然更快，但此时差异仅约为一毫秒。

**完整更新日志**：
<https://github.com/obss/sahi/compare/0.12.2...0.12.3>

## 🚀 SAHI v0.12.2 发布说明

此补丁版本修复了对大量预测结果进行后处理时的内存不足和严重性能下降问题，同时包含自 `0.12.1`
以来积累的模型、打包和文档修复。

### 🐛 修复

- **后处理不再为大型输入分配 `N x N` 矩阵**
  ([#1395](https://github.com/obss/sahi/pull/1395))。v0.11 使用 shapely `STRtree`，只比较
  相邻的边界框；v0.12 将其替换为稠密矩阵，无论边界框如何布局，时间和空间复杂度都是 `O(N^2)`。
  TorchVision 后端没有输入规模保护，会在 GPU 上构建七个 `N x N` 张量，因此最先耗尽内存。
  greedy 循环只会使用 `matrix >= match_threshold` 的结果，而不会使用度量值本身，因此现在会根据
  STRtree 报告的相交对直接构建经过阈值过滤的邻接关系，并以 CSR 格式存储。修复
  [#1374](https://github.com/obss/sahi/issues/1374)。
- 支持按类名加载本地 **RF-DETR** 模型，并修正 Roboflow 文档
  ([#1394](https://github.com/obss/sahi/pull/1394))。
- MMDetection 的 `has_mask` 现在可以处理 `RepeatDataset`
  ([#1387](https://github.com/obss/sahi/pull/1387))。
- 在 `import_utils` 中强制执行**依赖项和最低版本检查**
  ([#1377](https://github.com/obss/sahi/pull/1377))。
- 所有 **OpenCV 发行包**保持相同版本，避免安装相互冲突的软件包
  ([#1393](https://github.com/obss/sahi/pull/1393))。

### 📚 文档

- 更新并补全中文翻译 ([#1371](https://github.com/obss/sahi/pull/1371))。
- 文档默认使用 **YOLO26**，并链接至 Ultralytics YOLO26 页面
  ([#1386](https://github.com/obss/sahi/pull/1386))；CLI 模型列表中也加入了 YOLO26
  ([#1378](https://github.com/obss/sahi/pull/1378))。

### 🧹 维护与 CI

- 将 `astral-sh/setup-uv` 从 8.2.0 升级到 8.3.2
  ([#1389](https://github.com/obss/sahi/pull/1389))，并更新 `actions/checkout` / `actions/cache`
  ([#1385](https://github.com/obss/sahi/pull/1385))。
- 将 `build` 的版本要求放宽到 `>=0.10,<1.6`
  ([#1382](https://github.com/obss/sahi/pull/1382))。

### ⚡ 性能

33337 个边界框，使用 `IOS` 度量，阈值为 `0.3`。优化前后的输出相同
（`greedy_nmm` 生成 6571 个预测结果，`nmm` 生成 4639 个预测结果）。

CPU（Intel Core i7-13850HX）：

| 后端 | greedy_nmm 优化前 | 优化后 | nmm 优化前 | 优化后 |
| ---- | -----------------: | -----: | ---------: | -----: |
| numpy | 15.88s | 0.18s | 27.06s | 0.21s |
| torchvision | 6.22s | 0.18s | 17.34s | 0.21s |
| numba | 1.53s | 1.55s | 18.56s | 0.22s |

CUDA（RTX 4000 Ada Laptop，12 GB）：

| 后端 | greedy_nmm 优化前 | 优化后 | nmm 优化前 | 优化后 |
| ---- | -----------------: | -----: | ---------: | -----: |
| numpy | 15.93s | 0.26s | 27.00s | 0.21s |
| torchvision | OOM，4.14 GiB | 0.17s | OOM，4.14 GiB | 0.23s |
| numba | 1.09s | 1.09s | 18.82s | 0.22s |

少于 2000 个边界框的输入以及任何非正数阈值仍使用速度更快的稠密路径。

**完整更新日志**：
<https://github.com/obss/sahi/compare/0.12.1...0.12.2>

## 🚀 SAHI v0.12.0 发布说明

这是 SAHI 迄今为止规模最大的版本之一。自 `0.11.34` 以来共包含 **95 个提交**
（同时纳入了 `0.11.35`/`0.11.36` 热修复版本），带来了重新设计的后处理引擎、
真正的批量推理、无 PyTorch 核心、新增的开放词汇和分割模型，以及全面重构的文档。

### 🚀 关键更新

#### ⚡ 批量推理、无 PyTorch 核心与加速后处理后端

- **批量推理**：端到端批量处理切片，大幅提升 GPU 吞吐量
  ([#1336](https://github.com/obss/sahi/pull/1336))。
- **无 PyTorch 核心**：核心切片和后处理流程不再硬依赖 PyTorch；只需安装所用后端需要的依赖
  ([#1336](https://github.com/obss/sahi/pull/1336))。
- **可插拔后处理后端**：NMS/NMM 可以在以下后端运行：
  **NumPy**（无重型依赖）、**Numba**（JIT 加速 CPU）或
  **TorchVision**（GPU）；系统会根据当前环境自动选择
  ([#1336](https://github.com/obss/sahi/pull/1336))。

#### 🧠 新增模型支持

- **GroundingDINO (HuggingFace)**：通过 SAHI 的切片流程进行零样本、文本提示驱动的开放词汇检测，
  并提供专用的演示 notebook
  ([#1361](https://github.com/obss/sahi/pull/1361))。
- **HuggingFace 通用分割**
  ([#1360](https://github.com/obss/sahi/pull/1360))。
- **RF-DETR-Seg** 分割模型
  ([#1315](https://github.com/obss/sahi/pull/1315))。
- **YOLOE** 检测模型 ([#1268](https://github.com/obss/sahi/pull/1268))。
- **YOLO-World** 开放词汇检测
  ([#1267](https://github.com/obss/sahi/pull/1267))。
- 在 Ultralytics 后端、CLI、文档和 notebooks 中支持 **YOLO26**
  ([#1321](https://github.com/obss/sahi/pull/1321),
  [#1322](https://github.com/obss/sahi/pull/1322),
  [#1356](https://github.com/obss/sahi/pull/1356))。

#### 🎚️ 更精细的切片与后处理控制

- 在 `get_sliced_prediction` 中新增 **`force_postprocess_type`**
  ([#1346](https://github.com/obss/sahi/pull/1346))。
- 所有预测 API 均支持在每次调用时覆盖 **`confidence_threshold`**
  ([#1352](https://github.com/obss/sahi/pull/1352))。
- Python API 和 CLI 中的 `get_sliced_prediction` 均支持**进度条和进度回调**
  ([#1255](https://github.com/obss/sahi/pull/1255))。

#### 📚 文档

- 文档迁移至 **Zensical**，并全面清理代码类型标注和格式
  ([#1344](https://github.com/obss/sahi/pull/1344))。
- 新增**中文 (zh) 翻译**并保持同步
  ([#1253](https://github.com/obss/sahi/pull/1253),
  [#1332](https://github.com/obss/sahi/pull/1332),
  [#1347](https://github.com/obss/sahi/pull/1347))。
- 新增 API 参考、后处理后端指南、安全政策和行为准则
  ([#1257](https://github.com/obss/sahi/pull/1257),
  [#1272](https://github.com/obss/sahi/pull/1272),
  [#1349](https://github.com/obss/sahi/pull/1349))。

### ✨ 性能与改进

- **显著加速后处理**：NMS、NMM 和 GREEDYNMM 现使用 shapely `STRtree` 空间索引，
  大幅加速包含大量切片或检测结果的图像合并
  ([#1248](https://github.com/obss/sahi/pull/1248))。
- 加速 `read_image_as_pil`，提高切片吞吐量
  ([#1353](https://github.com/obss/sahi/pull/1353))。
- 改进预测和切片过程中的性能与资源管理
  ([#1263](https://github.com/obss/sahi/pull/1263))。
- 提升 `nms` 性能，并正确处理空预测结果
  ([#1288](https://github.com/obss/sahi/pull/1288))。
- 使用轻量级内置函数 `yolo_bbox_to_voc_bbox` 替代 `pybboxes`
  ([#1320](https://github.com/obss/sahi/pull/1320))，并移除 `pybboxes` 和
  固定版本的 `opencv-python` 约束
  ([#1325](https://github.com/obss/sahi/pull/1325))。

### 🐞 Bug 修复

- 修复空 `shapely_annotation.multipolygon` 导致边界框为空的问题
  ([#1140](https://github.com/obss/sahi/pull/1140))。
- 修复 Detectron2 模型的无效分割掩码
  ([#1262](https://github.com/obss/sahi/pull/1262))。
- 修正 `BoundingBox` 中的边距计算
  ([#1286](https://github.com/obss/sahi/pull/1286))。
- 修复 `read_image_as_pil` 对 CHW 格式图像的处理
  ([#1287](https://github.com/obss/sahi/pull/1287))。
- 校验 `get_slice_bboxes` 中的重叠率（必须小于 `1.0`）
  ([#1285](https://github.com/obss/sahi/pull/1285))。
- 修正 `RTDetrDetectionModel` 中模型路径无效时的错误消息
  ([#1266](https://github.com/obss/sahi/pull/1266))。
- 修复后处理模块中不正确的类型标注
  ([#1327](https://github.com/obss/sahi/pull/1327))。
- Ultralytics 模型支持更多格式，并改进任务处理
  ([#1321](https://github.com/obss/sahi/pull/1321))。
- 新增 `pywinpty`，提升 Windows 开发兼容性
  ([#1319](https://github.com/obss/sahi/pull/1319))。

### 🧹 维护与 CI

- 将所有 GitHub Actions 固定到提交 SHA，提升供应链安全性
  ([#1351](https://github.com/obss/sahi/pull/1351))。
- 新增多操作系统 CI 矩阵，并使用更清晰的工作流名称
  ([#1334](https://github.com/obss/sahi/pull/1334))。
- CI 和文档升级至 Python 3.12/3.13
  ([#1259](https://github.com/obss/sahi/pull/1259),
  [#1260](https://github.com/obss/sahi/pull/1260))。
- 移除已弃用的 YOLOv5 辅助函数、旧版 `requirements.txt`、MMDet 工作流和未使用的 Netlify 配置
  ([#1326](https://github.com/obss/sahi/pull/1326),
  [#1342](https://github.com/obss/sahi/pull/1342),
  [#1341](https://github.com/obss/sahi/pull/1341),
  [#1335](https://github.com/obss/sahi/pull/1335))。
- 将依赖更新至 `numpy<3.0`、`torchvision 0.23.0`，并纳入大量 Dependabot 依赖更新
  （现在也覆盖 pip）。

### 🙌 新贡献者

- @vinnik-dmitry07 在 [#1140](https://github.com/obss/sahi/pull/1140) 中首次贡献
- @nikvo1 在 [#1248](https://github.com/obss/sahi/pull/1248) 中首次贡献
- Christopher Field (@volks73) 在 [#1262](https://github.com/obss/sahi/pull/1262) 中首次贡献
- Haotian Gong (@ZephyrKeXiner) 在 [#1253](https://github.com/obss/sahi/pull/1253) 中首次贡献
- Yogendra Singh (@yogendrasinghx) 在 [#1326](https://github.com/obss/sahi/pull/1326) 中首次贡献
- Ivan Buldakov (@ibuldakov) 在 [#1315](https://github.com/obss/sahi/pull/1315) 中首次贡献
- Vignesh Suresh (@srikrishnavignesh) 在 [#1360](https://github.com/obss/sahi/pull/1360) 中首次贡献
- Ömer Günaydın (@siromermer) 在 [#1361](https://github.com/obss/sahi/pull/1361) 中首次贡献

**完整更新日志**：
<https://github.com/obss/sahi/compare/0.11.34...0.12.0>

## 🚀 SAHI v0.11.31 发布说明

我们很高兴地宣布 SAHI v0.11.31 版本，包含重要的 Bug 修复和改进！

## 🆕 更新内容

- 使 Category 不可变并添加测试 - @gboeer 在
  <https://github.com/obss/sahi/pull/1206>
- 更新 greedy_nmm 的文档字符串 - @kikefdezl 在
  <https://github.com/obss/sahi/pull/1205>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1208>

## 🙌 新贡献者

- @kikefdezl 在 <https://github.com/obss/sahi/pull/1205> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.30...0.11.31>

## 🚀 SAHI v0.11.30 发布说明

我们很高兴地宣布 SAHI v0.11.30 版本，改进了性能追踪、增强了测试基础设施，并提升了开发者体验！

### 📈 里程碑

- **引用 SAHI 的学术论文达到 400 篇！**
  ([#1168](https://github.com/obss/sahi/pull/1168))

### 🚀 关键更新

#### ⚡️ 性能与监控

- **修复了 `get_sliced_prediction` 中的后处理耗时追踪**：现在可以正确分离切片、预测和后处理的耗时，实现准确的性能监控
  ([#1201](https://github.com/obss/sahi/pull/1201)) - 感谢 @Toprak2！

#### 🧩 框架更新

- **重构 Ultralytics 支持**，增加 ONNX 模型支持和更好的兼容性
  ([#1184](https://github.com/obss/sahi/pull/1184))
- **更新 TorchVision 支持**至最新 API
  ([#1182](https://github.com/obss/sahi/pull/1182))
- **改进 Detectron2 支持**，优化配置处理以防止 KeyError 问题
  ([#1116](https://github.com/obss/sahi/pull/1116)) - 感谢 @Arnesh1411！
- **新增 Roboflow 框架支持**，用于 Roboflow Universe 的 RF-DETR 模型
  ([#1161](https://github.com/obss/sahi/pull/1161)) - 感谢 @nok！
- **移除 deepsparse 集成**，该框架已停止维护
  ([#1164](https://github.com/obss/sahi/pull/1164))

#### 🧪 测试基础设施

- **测试套件迁移至 pytest**
  ([#1187](https://github.com/obss/sahi/pull/1187))
    - 通过更好的并行执行加速测试
    - 扩展 Python 版本覆盖（3.8、3.9、3.10、3.11、3.12）
    - 更新至更新的 PyTorch 版本以实现更好的兼容性测试
    - 改进测试组织和可维护性
- **重构 MMDetection 测试**以提高可靠性
  ([#1185](https://github.com/obss/sahi/pull/1185))

#### 💻 开发者体验

- **新增 Context7 MCP 集成**，用于 AI 辅助开发
  ([#1198](https://github.com/obss/sahi/pull/1198))
    - SAHI 的文档现已在 [Context7 MCP](https://context7.com/obss/sahi) 中建立索引
    - 为 AI 编码助手提供最新的、版本特定的代码示例
    - 包含 [llms.txt](https://context7.com/obss/sahi/llms.txt) 文件，用于 AI 可读文档
    - 查看 [Context7 MCP 安装指南](https://github.com/upstash/context7#%EF%B8%8F-installation) 将 SAHI 文档集成到您的 AI 工作流程中

### 🛠️ 改进

#### 🧹 代码质量与安全性

- **不可变边界框**，用于线程安全操作
  ([#1194](https://github.com/obss/sahi/pull/1194),
  [#1191](https://github.com/obss/sahi/pull/1191)) - 感谢 @gboeer！
- **增强类型提示和文档字符串**
  ([#1195](https://github.com/obss/sahi/pull/1195)) - 感谢 @gboeer！
- **预测分数运算符重载**，支持直观的分数比较
  ([#1190](https://github.com/obss/sahi/pull/1190)) - 感谢 @gboeer！
- **PyTorch 现为软依赖**，提高灵活性
  ([#1162](https://github.com/obss/sahi/pull/1162)) - 感谢 @ducviet00！

### 🏗️ 基础设施与稳定性

- **改进依赖管理**和文档
  ([#1183](https://github.com/obss/sahi/pull/1183))
- **增强 pyproject.toml 配置**，实现更好的包管理
  ([#1181](https://github.com/obss/sahi/pull/1181))
- **优化 CI/CD 工作流**，用于 MMDetection 测试
  ([#1186](https://github.com/obss/sahi/pull/1186))

### 🐛 Bug 修复

- 修复 CUDA 设备选择，支持 cuda:0 以外的设备
  ([#1158](https://github.com/obss/sahi/pull/1158)) - 感谢 @0xf21！
- 修正参数命名，将 'confidence' 改为 'threshold' 以保持一致性
  ([#1180](https://github.com/obss/sahi/pull/1180)) - 感谢 @nok！
- 修复设备选择函数中的正则表达式格式
  ([#1165](https://github.com/obss/sahi/pull/1165))
- 解决未安装 PyTorch 时的 torch 导入错误
  ([#1172](https://github.com/obss/sahi/pull/1172)) - 感谢 @ducviet00！
- 修复 `AutoDetectionModel.from_pretrained` 的模型实例化问题
  ([#1158](https://github.com/obss/sahi/pull/1158))

### 📦 依赖项

- 将 OpenCV 包从 4.10.0.84 更新至 4.11.0.86
  ([#1171](https://github.com/obss/sahi/pull/1171)) - 感谢 @ducviet00-h2！
- 移除已停止维护的 matplotlib-stubs 依赖
  ([#1169](https://github.com/obss/sahi/pull/1169))
- 清理未使用的配置文件
  ([#1199](https://github.com/obss/sahi/pull/1199))

### 📚 文档

- 新增 context7.json 以改进 AI 工具集成
  ([#1200](https://github.com/obss/sahi/pull/1200))
- 更新 README 中的贡献者信息
  ([#1175](https://github.com/obss/sahi/pull/1175),
  [#1179](https://github.com/obss/sahi/pull/1179))
- 新增 Roboflow+SAHI Colab 教程链接
  ([#1177](https://github.com/obss/sahi/pull/1177))

### 🙏 致谢

特别感谢所有让此版本成为可能的贡献者：@nok、@gboeer、@Toprak2、@Arnesh1411、@0xf21、@ducviet00、@ducviet00-h2、@p-constant 和 @fcakyon！

---

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.24...0.11.30>

## 🚀 SAHI v0.11.29 发布说明

### 🆕 更新内容

- 使边界框不可变 - @gboeer 在
  <https://github.com/obss/sahi/pull/1194>
- 改进类型提示和文档字符串 - @gboeer 在
  <https://github.com/obss/sahi/pull/1195>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1196>

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.28...0.11.29>

## 🚀 SAHI v0.11.28 发布说明

### 🆕 更新内容

- 为预测分数添加运算符重载 - @gboeer 在
  <https://github.com/obss/sahi/pull/1190>
- 改进 detectron2 支持 - @Arnesh1411 在
  <https://github.com/obss/sahi/pull/1116>
- 为边界框使用不可变参数 - @gboeer 在
  <https://github.com/obss/sahi/pull/1191>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1192>

### 🙌 新贡献者

- @Arnesh1411 在 <https://github.com/obss/sahi/pull/1116> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.27...0.11.28>

## 🚀 SAHI v0.11.27 发布说明

## 🆕 更新内容

- 修复：将推理方法中的 'confidence' 更新为 'threshold' - @nok 在
  <https://github.com/obss/sahi/pull/1180>
- 更新 README.md - @nok 在 <https://github.com/obss/sahi/pull/1179>
- 改进 pyproject.toml - @fcakyon 在 <https://github.com/obss/sahi/pull/1181>
- 重构依赖管理和部分文档 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1183>
- 更新：重构 ultralytics 支持 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1184>
- 重构 mmdet 测试 - @fcakyon 在 <https://github.com/obss/sahi/pull/1185>
- 更新 torchvision 支持至最新 API - @fcakyon 在
  <https://github.com/obss/sahi/pull/1182>
- 优化 mmdet 工作流触发条件 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1186>
- 迁移测试至 pytest - @fcakyon 在
  <https://github.com/obss/sahi/pull/1187>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1188>

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.26...0.11.27>

## 🚀 SAHI v0.11.26 发布说明

### 🆕 更新内容

- 将 opencv 包从 `4.10.0.84` 升级至 `4.11.0.86` - @ducviet00-h2 在
  <https://github.com/obss/sahi/pull/1171>
- 新增 Roboflow 框架（RFDETR 模型）- @nok 在
  <https://github.com/obss/sahi/pull/1161>
- 将新贡献者添加到 readme - @fcakyon 在
  <https://github.com/obss/sahi/pull/1175>
- 将 roboflow+sahi colab 链接添加到 readme - @fcakyon 在
  <https://github.com/obss/sahi/pull/1177>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1176>

### 🙌 新贡献者

- @ducviet00-h2 在 <https://github.com/obss/sahi/pull/1171> 中首次贡献
- @nok 在 <https://github.com/obss/sahi/pull/1161> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.25...0.11.26>

## 🚀 SAHI v0.11.25 发布说明

### 🆕 更新内容

- 更新 readme 中的 sahi 引用 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1168>
- 移除已停止维护的 matplotlib-stubs - @fcakyon 在
  <https://github.com/obss/sahi/pull/1169>
- 修复 torch 导入错误 - @ducviet00 在
  <https://github.com/obss/sahi/pull/1172>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1173>

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.24...0.11.25>

## 🚀 SAHI v0.11.24 发布说明

### 🆕 更新内容

- 修复拼写错误和脚本 URL - @gboeer 在
  <https://github.com/obss/sahi/pull/1155>
- 修复 CI 工作流 bug - @Dronakurl 在 <https://github.com/obss/sahi/pull/1156>
- `[文档]` 修复拼写错误 - @gboeer 在 <https://github.com/obss/sahi/pull/1157>
- 移除 deepsparse 集成 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1164>
- 修复：使 PyTorch 不再是硬依赖 - @ducviet00 在
  <https://github.com/obss/sahi/pull/1162>
- 修复：支持指定 cuda:0 以外的设备 - @0xf21 在
  <https://github.com/obss/sahi/pull/1158>
- 修复：修正 select_device 函数中的正则表达式格式 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1165>
- 为 yolov8onnx 添加 TensorrtExecutionProvider - @p-constant 在
  <https://github.com/obss/sahi/pull/1091>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1166>

### 🙌 新贡献者

- @gboeer 在 <https://github.com/obss/sahi/pull/1155> 中首次贡献
- @ducviet00 在 <https://github.com/obss/sahi/pull/1162> 中首次贡献
- @0xf21 在 <https://github.com/obss/sahi/pull/1158> 中首次贡献
- @p-constant 在 <https://github.com/obss/sahi/pull/1091> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.23...0.11.24>

## 🚀 SAHI v0.11.23 发布说明

### 🆕 更新内容

- 修复(CI)：numpy 依赖修复 #1119 - @Dronakurl 在
  <https://github.com/obss/sahi/pull/1144>
- 修复：Predict 无法在源目录中找到 TIF 文件 - @dibunker 在
  <https://github.com/obss/sahi/pull/1142>
- 修复 demo Notebooks 中的拼写错误 - @picjul 在
  <https://github.com/obss/sahi/pull/1150>
- 修复：修复多边形修复和空多边形问题，见 #1118 - @mario-dg 在
  <https://github.com/obss/sahi/pull/1138>
- 改进包 CI 日志 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1151>

### 🙌 新贡献者

- @dibunker 在 <https://github.com/obss/sahi/pull/1142> 中首次贡献
- @picjul 在 <https://github.com/obss/sahi/pull/1150> 中首次贡献
- @mario-dg 在 <https://github.com/obss/sahi/pull/1138> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.22...0.11.23>

## 🚀 SAHI v0.11.22 发布说明

### 🆕 更新内容

- 改进对最新 mmdet (v3.3.0) 的支持 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1129>
- 改进对最新 yolov5-pip 和 ultralytics 版本的支持 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1130>
- 支持最新的 huggingface/transformers 模型 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1131>
- 重构 coco 到 yolo 的转换，更新文档 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1132>
- 升级版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/1134>

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.21...0.11.22>

### 📚 核心文档文件

#### 📦 [预测工具](predict.md)

- 执行目标检测推理的详细指南
- 标准和切片推理示例
- 批量预测用法
- 推理时的类别排除
- 可视化参数和导出格式
- 各模型集成的交互式示例（YOLOv8、MMDetection 等）

#### ✂️ [切片工具](slicing.md)

- 大图像和数据集切片指南
- 图像切片示例
- COCO 数据集切片示例
- 交互式示例 notebook 参考

#### 🐒 [COCO 工具](coco.md)

- 处理 COCO 格式数据集的全面指南
- 数据集创建和操作
- COCO 数据集切片
- 数据集拆分（训练集/验证集）
- 类别筛选和更新
- 基于面积的筛选
- 数据集合并
- 格式转换（COCO ↔ YOLO）
- 数据集采样工具
- 统计计算
- 结果验证

#### 💻 [CLI 命令](cli.md)

- SAHI 命令行界面完整参考
- 预测命令
- FiftyOne 集成
- COCO 数据集操作
- 环境信息
- 版本检查
- 自定义脚本用法

#### 👁️ [FiftyOne 集成](fiftyone.md)

- 使用 FiftyOne 可视化和分析预测的指南
- 数据集可视化
- 结果探索
- 交互式分析

#### 📓 交互式示例

所有文档文件都配有 [demo 目录](https://github.com/obss/sahi/tree/main/demo) 中的交互式 Jupyter notebook：

- `slicing.ipynb` - 切片操作演示
- `inference_for_ultralytics.ipynb` - YOLOv8/YOLO11/YOLO26 集成
- `inference_for_ultralytics_yoloe.ipynb` - YOLOE 集成
- `inference_for_yolov5.ipynb` - YOLOv5 集成
- `inference_for_mmdetection.ipynb` - MMDetection 集成
- `inference_for_detectron2.ipynb` - Detectron2 集成
- `inference_for_huggingface.ipynb` - HuggingFace 模型集成
- `inference_for_groundingdino.ipynb` - GroundingDINO 零样本检测
- `inference_for_torchvision.ipynb` - TorchVision 模型集成
- `inference_for_rtdetr.ipynb` - RT-DETR 集成
- `inference_for_roboflow.ipynb` - Roboflow RF-DETR 集成

### 🚦 快速上手

如果您是 SAHI 新用户：

1. 从[预测工具](predict.md)开始，了解基本推理
2. 探索[切片工具](slicing.md)，学习处理大图像
3. 查看 [CLI 命令](cli.md)，了解命令行用法
4. 深入 [COCO 工具](coco.md)，学习数据集操作
5. 尝试 [demo 目录](https://github.com/obss/sahi/tree/main/demo) 中的交互式 notebook，获取实践经验

## 🚀 SAHI v0.11.21 发布说明

### 🆕 更新内容

- 使用预训练或自定义模型在推理时排除类别 - @gguzzy 在
  <https://github.com/obss/sahi/pull/1104>
- pyproject.toml、pre-commit、ruff、uv 和类型问题修复 #1119 - @Dronakurl 在
  <https://github.com/obss/sahi/pull/1120>
- 在 predict 文档中添加类别排除示例 - @gguzzy 在
  <https://github.com/obss/sahi/pull/1125>
- 添加 OBB 示例 - @fcakyon 在 <https://github.com/obss/sahi/pull/1126>
- 修复 predict 函数中的类型提示拼写错误 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1111>
- 移除 numpy<2 上限限制 - @weiji14 在
  <https://github.com/obss/sahi/pull/1112>
- 修复 readme 中的 CI 徽章 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1124>
- 修复 pyproject.toml 中的版本 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1127>

### 🙌 新贡献者

- @Dronakurl 在 <https://github.com/obss/sahi/pull/1120> 中首次贡献
- @gguzzy 在 <https://github.com/obss/sahi/pull/1104> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.20...0.11.21>

## 🚀 SAHI v0.11.20 发布说明

### 🆕 更新内容

- 添加 yolo11 和 ultralytics OBB 任务支持 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1109>
- 支持最新 opencv 版本 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1106>
- 简化 yolo 检测模型代码 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1107>
- 固定 shapely>2.0.0 - @weiji14 在 <https://github.com/obss/sahi/pull/1101>

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.19...0.11.20>

## 🚀 SAHI v0.11.19 发布说明

### 🆕 更新内容

- 修复 CI actions - @fcakyon 在 <https://github.com/obss/sahi/pull/1073>
- 更新 mmdet 模型的 has_mask 方法（处理边界情况）- @ccomkhj 在
  <https://github.com/obss/sahi/pull/1066>
- 处理另一个自相交的边界情况 - @sergiev 在
  <https://github.com/obss/sahi/pull/982>
- 更新 README.md - @fcakyon 在 <https://github.com/obss/sahi/pull/1077>
- 移除无法正常工作的 yolonas 支持 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1097>
- 移除 yolonas 支持（第二部分）- @fcakyon 在
  <https://github.com/obss/sahi/pull/1098>
- 更新 mmdet 模型的 has_mask 方法（处理 ConcatDataset）- @ccomkhj 在
  <https://github.com/obss/sahi/pull/1092>

### 🙌 新贡献者

- @ccomkhj 在 <https://github.com/obss/sahi/pull/1066> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.18...0.11.19>

## 🚀 SAHI v0.11.18 发布说明

### 🆕 更新内容

- 添加 yolov8 mask 支持，mask 处理速度提升 4-5 倍 - @mayrajeo 在
  <https://github.com/obss/sahi/pull/1039>
- 修复 mmdet 模型的 has_mask 方法 - @Alias-z 在
  <https://github.com/obss/sahi/pull/1054>
- 修复切片 COCO 时的 `TypeError: 'GeometryCollection' object is not subscriptable` 问题 - @Alias-z 在
  <https://github.com/obss/sahi/pull/1047>
- 支持 opencv-python 4.9 版本 - @iokarkan 在
  <https://github.com/obss/sahi/pull/1041>
- 为 numpy 依赖添加上限 - @fcakyon 在
  <https://github.com/obss/sahi/pull/1057>
- 添加更多单元测试 - @MMerling 在 <https://github.com/obss/sahi/pull/1048>
- 升级 CI actions - @fcakyon 在 <https://github.com/obss/sahi/pull/1049>

### 🙌 新贡献者

- @iokarkan 在 <https://github.com/obss/sahi/pull/1041> 中首次贡献
- @MMerling 在 <https://github.com/obss/sahi/pull/1048> 中首次贡献
- @Alias-z 在 <https://github.com/obss/sahi/pull/1047> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.16...0.11.18>

## 🚀 SAHI v0.11.16 发布说明

## 🚀 SAHI v0.11.15 发布说明

## 🚀 SAHI v0.11.14 发布说明

### 🆕 更新内容

- 支持 Deci-AI YOLO-NAS 模型 - @ssahinnkadir 在
  <https://github.com/obss/sahi/pull/874>
- Detectron2 模型的显著速度提升 - @MyosQ 在
  <https://github.com/obss/sahi/pull/865>
- 支持 ultralytics>=8.0.99 - @eVen-gits 在
  <https://github.com/obss/sahi/pull/873>
- 文档拼写错误和缺失值修复 - @Hamzalopode 在
  <https://github.com/obss/sahi/pull/859>
- 更新版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/876>
- 更新 black 版本 - @fcakyon 在 <https://github.com/obss/sahi/pull/877>

### 🙌 新贡献者

- @Hamzalopode 在 <https://github.com/obss/sahi/pull/859> 中首次贡献
- @eVen-gits 在 <https://github.com/obss/sahi/pull/873> 中首次贡献
- @MyosQ 在 <https://github.com/obss/sahi/pull/865> 中首次贡献

**完整更新日志**：<https://github.com/obss/sahi/compare/0.11.13...0.11.14>

## 🚀 SAHI v0.11.13 发布说明

## 🚀 SAHI v0.11.12 发布说明

## 🚀 SAHI v0.11.11 发布说明

## 🚀 SAHI v0.11.10 发布说明

## 🚀 SAHI v0.11.9 发布说明

## 🚀 SAHI v0.11.8 发布说明

## 🚀 SAHI v0.11.7 发布说明

## 🚀 SAHI v0.11.6 发布说明

## 🚀 SAHI v0.11.5 发布说明

## 🚀 SAHI v0.11.4 发布说明

## 🚀 SAHI v0.11.3 发布说明

## 🚀 SAHI v0.11.2 发布说明

## 🚀 SAHI v0.11.1 发布说明
