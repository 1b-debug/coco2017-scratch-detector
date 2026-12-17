# COCO → KITTI Tracking · road-user detection

[Full results / 全量结果](../results/paired/tables.md) · [Counts, hashes / 计数与摘要](../results/paired/receipts.json)

七段正式序列共 3,320 帧。汽车宏平均 AP50 的三组配对差为 +1.170、−2.006、+1.731，均值 +0.298。重采样 5 个地理组，95% 区间 [−0.481, +1.242]。两个方向均未达到预注册胜出条件。0018、0020 没有合格行人，表中保留误报计数。预训练模型的汽车 AP50 为 54.789，单列。

For the 12-frame pilot, reuse the private PyTorch references produced below. Run `python -m kitti_transfer.metric_parity ../../experiments/coco-v1/coco-v1-tiny-12000-s17/final.onnx ../../data/kitti/training ../../experiments/transfer-pilot/new-reference`. Both paths produced identical AP and counts. Pedestrian AP50 was 8.587 with 4 matches and 2,244 false positives. Car AP was undefined with 1,016 false positives. The very low threshold is used for ranking. These pilot counts have no formal inferential role.

[Protocol / 预注册](protocol.md) · [Scoring / 计分](score.py) · [Parity / 双后端核验](parity.py)

此处检验 COCO 六类自训模型迁移到左目图像后的二维 AP。定义见协议。跨域类别只保留汽车和行人。Cyclist 为人车组合，按协议在行人任务中忽略其区域。自训 TinyDet 和 YOLO11n 共用 12,000 图、3,000 更新、384 像素输入，官方预训练模型单列。旗舰的历史六类权重用于双目三维跟踪，两条实验有不同的模型和输入规格。

Use Python 3.11 with the CPU runtime of the paired COCO benchmark. Get [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) left colour training images and training labels subject to the dataset's terms. Use the split file from the companion tracking repository and locally produced paired-v1 endpoints. Preserve the exact split file bytes including LF. The official baseline uses the COCO-trained YOLO11n ONNX file identified by the digest in __main__.py. Review Ultralytics license terms before reuse. Raw input, checkpoints and per-frame results remain local.

## Run from the detector repository

Examples assume the five technical repositories live side by side, a shared data and experiments directory sits one level above their parent and an external weights directory contains the official model. Adjust the paths for a standalone checkout.

```text
python -m pytest -q kitti_transfer
python -m kitti_transfer pilot ../../data/kitti/training ../robust-multisensor-tracking/configs/split.json ../../experiments/coco-v1 ../../../coco2017/weights/yolo11n.onnx ../../experiments/transfer-pilot/new
```

After freezing the study, replace pilot with evaluation and use a fresh destination. The evaluation command processes seven full sequences and seven endpoints. Repeating a command verifies completed pairs, then resumes missing pairs in new attempt files. Only one process may write to a destination. Add `--replay` to recompute from saved predictions and labels without calling the detector. This verifies prediction digests and scores. It does not rerun image preprocessing. Budget 15–35 CPU minutes based on short development checks, including image decoding, compression and evaluation. Reserve 1 GiB of output space above the disk guard. Throughput depends on competing jobs.

`summary.json` lists sequence records under results. Each includes AP50 and AP75 in points, usable targets, matches, misses, false positives, ignored and invalid predictions. The evaluation summary includes paired deltas in seed order 17, 29, 43, empty sequences, discarded bootstrap samples and intervals. A null AP never stands for a zero. The low 0.001 score threshold retains detections for the precision–recall curve, so these FP totals are unsuitable for deployment threshold claims.

## Development checks / 开发实测

用同一批参考张量和导出文件复算，行人 AP50 为 8.587 点，汽车无有效真值。两种后端在两个阈值的计数和 AP 均一致。The following check replays both backends on 12 pilot frames with exact AP and count equality. Only four pedestrian instances qualify, so this tests implementation consistency.

```sh
python -m kitti_transfer.metric_parity ../../experiments/coco-v1/coco-v1-tiny-12000-s17/final.onnx ../../data/kitti/training ../../experiments/transfer-pilot/reference02
```

序列 0000 前 12 帧只有 4 个符合本协议的行人真值实例，没有合格汽车真值。汽车 AP 返回空值，三组仍列出误报。两次试跑及第二次的离线复算均保留这些计数。样本过少，不能据此排列模型优劣。开发运行的 12 帧累计推理耗时分别为 TinyDet 0.201 秒、自训 YOLO11n 0.344 秒、官方 YOLO11n 0.302 秒。未预热，排除文件读取，不能与正式 COCO 计时合并。

The parity utility is tied to the exact audited local pilot checkpoint because it reads a full training checkpoint. Run the first command in the training environment with CPU PyTorch and the second in the CPU ONNX environment with SciPy. Only use the original audited checkpoint. The output folder stores private image tensors.

```text
python -m kitti_transfer.parity torch ../../experiments/coco-v1/coco-v1-tiny-12000-s17 ../../data/kitti/training ../../experiments/transfer-pilot/new-reference
python -m kitti_transfer.parity onnx ../../experiments/coco-v1/coco-v1-tiny-12000-s17 ../../data/kitti/training ../../experiments/transfer-pilot/new-reference
```

Two independent runs yielded identical parity reports. All 12 preprocessed tensors matched exactly. Maximum absolute errors were 1.3352e−5 for raw heads, 6.1036e−5 pixels for corners and 5.3645e−7 for scores. The 3,600 matched predictions agreed on class. Two swapped rank positions, so decoded lists should be compared by assignment with tolerances rather than by byte identity.
