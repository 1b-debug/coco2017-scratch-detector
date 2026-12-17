# COCO → KITTI Tracking · T10 · 2026-12-17 UTC+08

## 预注册

检验同预算 COCO 自训检测器跨域到车载相机后的二维检测效果。主比较为 TinyDet 与随机初始化 YOLO11n 的 Car 序列宏平均 AP50 之差。三个种子差值均为正且均值至少 1 点才称 TinyDet 在此预算更好。反向采用对称判据。行人和 AP75 仅描述。先列每序列每种子，再逐种子计算宏平均，最后等权平均三种子。报告按地理组有放回抽样 10,000 次的百分位 95% 区间，种子 31415，三次训练视为重复测量。组数很少，不推断总体显著性。

只用 KITTI Tracking 训练部分左彩色相机。开发只用 0000 前 12 帧试接线。正式评估 0010、0011、0012、0013、0018、0019、0020 共 3,320 帧，在旗舰 M3 复核冻结后一次执行。固定旗舰 configs/split.json 的 SHA-256 为 `1ff7c70a595eb03e31f8612c189a50460af4fd5f222188813a3f27582e403599`。不按评测结果调阈值。任一源摘要不符、输入不完整、非有限数时停止，保留失败尝试。无新训练。

## Frozen endpoints

Use paired-v1 TinyDet and YOLO11n endpoints at update 3,000 on 12,000 COCO train2017 images, seeds 17, 29, 43. No KITTI fine tuning. Keep the official COCO-pretrained YOLO11n ONNX separate and descriptive. The historical six-class 640-pixel YOLO used in the flagship pipeline is outside this comparison. Both COCO validation partitions have prior use. COCO and KITTI have different acquisition processes but no exhaustive external pretraining overlap audit is available. This experiment cannot establish independent generalization for the official weights or independence of Raw drives.

Use CPU ONNX Runtime, four intra-op threads, batch one, 384-pixel letterbox, score cutoff 0.001, class-aware NMS 0.70 and global cap 300 before filtering. TinyDet uses the verified ranked-prefix decoder. Official decoding uses all 80 categories. Map only car to Car and person to Pedestrian. Other output categories do not vote. KITTI Cyclist combines rider and vehicle, so do not map it to bicycle or score person detections on its annotated region as ordinary pedestrians.

## Internal 2D AP

Sort predictions by decreasing score, with frame and output order breaking ties. Within each frame, greedily match the highest continuous pixel IoU among unused eligible same-class targets at IoU ≥0.50 or ≥0.75. Equal IoUs follow label order. Eligible means truncation 0, occlusion 0–2 and height >25 px. Unmatched predictions are ignored if height ≤25 px, if IoU ≥0.5 with an excluded same-class box, a Van for Car or a Person_sitting or Cyclist for Pedestrian, or if more than half the prediction area intersects any DontCare. Ignored regions have unlimited capacity. Invalid zero-area boxes after clipping are dropped and counted. Otherwise count false positives, including duplicate detections. AP is 100 times mean interpolated precision at 101 recall points from 0 to 1. No eligible GT gives null AP and an explicit FP count. Exclude only these nulls from macro means. This local protocol differs from both the KITTI leaderboard and COCOeval.

Each bootstrap replicate samples five geographic groups with replacement and includes every eligible sequence in each sampled group once per occurrence. The within-replicate mean weights each included sequence equally. Draws with no eligible sequence are counted in discarded and excluded from the interval. Empty-sequence false positives remain in the sequence reports.

## Checks

Before formal use, compare seed 17 TinyDet on development frames 0–11. Check raw outputs within 0.0002 absolute plus 0.0001 relative and decoded classes exactly, scores within 0.0001, padded corners within 0.02 pixels after reordering by same-class geometry if needed. Retain discrepancies and explain any failures before proceeding. Run 49 detector-sequence pairs once, saving per-frame predictions and hashes. Pilot determines the runtime estimate. No raw images or label files are redistributed.
