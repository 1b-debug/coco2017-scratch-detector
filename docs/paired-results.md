# COCO 2017 · 配对实验复核 / Paired study audit

**最终数据已齐 / Complete** · [38/38 COCO + 49/49 KITTI](../results/paired/tables.md)。下文记录旧版解码的阶段结果。正式结果统一采用 [ranked prefix](nms-prefix.md)，已完成的 13 份早期结果经预测文件摘要和 COCOeval 分数逐一核对。测速采用统一新版的记录。

[预注册方案 / Frozen protocol](paired-v1.md) · [汇总脚本 / Summarizer](../summarize_paired.py) · [单元测试 / Tests](../tests/test_paired_summary.py)

## 训练核验

训练版本 `5bbc821112aa5e327ee0ce70c7f0aaec641304f7`。训练池清单 SHA-256 为 `39d87e5332f2a27e965d2f2e60ccc71b129039dd84a6c73c03496e97ffc6744a`。六种配置各有三个种子，18 组均完成 3,000 次更新，每组曝光 48,000 张。小训练池包含 2,400 张不同图像，完整训练池包含 12,000 张。训练程序按顺序从同一缓存取前 N 项。脚本会从置乱种子重建每次抽样顺序，核对每一步的首个索引和增强种子，比较每组记录的 24 个输入批次摘要。24 个快照只覆盖部分更新。训练目录后期出现的未跟踪 `Ultralytics/` 保留在清单中，代码文件摘要逐项核对。每次检查还涉及 RGB 缓存、末步断点及 ONNX 文件。初始和末步张量摘要取自训练日志，脚本未重新初始化模型或反序列化断点。

|种子|2,400 首个索引|12,000 首个索引|首步增强种子|
|---:|---:|---:|---:|
|17|1263|9324|874556554|
|29|920|11066|4091991421|
|43|479|3868|1663587602|

## 首次阶段快照 · 2026-12-17

此处记录首次核验时的 **13/38 份评测回执**，含预训练对照两份。25 份尚未取得，不据此报告跨种子均值。下表仅为 4,500 张既有验证图像的复测，随机初始化各行均为种子 17。AP 为百分制点数，CPU 时延含预处理、网络与原始全量 NMS，排除文件读取。正式三种子表应按下节重新生成。

|随机初始化模型|训练图像|参数量|AP|小目标 AP|P50 毫秒|
|---|---:|---:|---:|---:|---:|
|TinyDet|2400|972369|1.541|0.338|87.40|
|TinyDet|12000|972369|2.824|1.048|82.86|
|YOLO11n|12000|2591010|3.784|0.723|24.73|
|TinyDet + stride 4|12000|1086236|2.913|0.652|1741.84|
|TinyDet + depthwise|12000|172625|0.888|0.236|121.77|

**预训练单列**。官方 YOLO11n 在同一六类子集复测 AP 33.833，小目标 AP 6.703，P50 33.35 毫秒。其既往监督与训练预算不同，不参与配对差。

种子 17 中，小目标头使小目标 AP 下降约 0.395 点（先求差再舍入），违反方案规定的逐种子正增益条件。轻量模型参数减少约 82%，本次端到端 P50 反而增加。额外的 stride 4 层将每张图潜在候选从 3,024 增至 12,240。原推理实现对全部超过阈值的候选做按类 NMS，之后才取前 300 个。不同解码实现的耗时须分开比较。

开发集案例按分数不低于 0.10、同类 IoU 不低于 0.50 贪心一对一匹配。先匹配所有非 crowd 标注，再以标注面积不超过 1,024 像素筛选小目标。按图像 ID、标注 ID 升序选首例。种子 17 中新增命中 233 个、反向丢失 55 个。新增首例为图像 3255 的行人 488352，反向首例为图像 17627 的汽车 244760。单阈值案例不计误报和排序，无法解释为 AP 改善。

## 复算 / Reproduction

Use Python 3.11 and NumPy. Run from the repository root with a separate frozen checkout and the original experiment directories. Retain the original bytes of all hashed sources. Each run uses a fresh output path.

```sh
python -m pytest -q tests/test_paired_summary.py
python summarize_paired.py --frozen ../coco-freeze-v1 --train ../coco-v1 --evals ../coco-eval-prefix-v1 --data ../data --pool ../coco384-v1 --official ../weights/yolo11n.onnx --output summary.json --table summary.md
```

The default command requires all 38 receipts. Use `--partial` only for an explicitly incomplete snapshot. Input paths correspond to the frozen code, training runs, evaluation runs, COCO folder with scale manifest, training pool and official ONNX export. Keep each decoder revision in its own evaluation directory. Use `evaluate_paired.py --replay` with the original positional arguments and split to independently rerun COCOeval on saved predictions. The summarizer checks prediction hashes, partitions and raw timing arrays and consumes existing score receipts. It does not rerun inference or COCOeval.

AP and paired differences use points in the generated tables. Raw COCOeval receipts retain fractions. The paired differences use the second arm minus the first in the frozen order. For each completed pair, bootstrap the three aligned seed differences 10,000 times with seed 31415. The 2.5th and 97.5th percentiles describe training variability on these images. The full JSON includes individual seeds, all class and size AP differences, timing differences, and provenance. Neither evaluation partition provides a fresh holdout. The first snapshot shows a negative small-AP change for seed 17 and a slower depthwise model despite fewer parameters. The pretrained model is a separate descriptive reference.
