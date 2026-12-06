# 小目标图像重采样对照

第三轮的图 338219 中，小行人在 384 推理时漏检，640 推理的预测框与标注 IoU 达到 0.960。提高训练分辨率也改善了整体 AP，小目标 AP 在两个种子下方向不同。本轮固定 640，把实验因素改为含小目标的图像被抽到的概率。 [前一轮的逐框证据](../results/resolution/diagnosis/paired_cases.json)

## 数据和抽样

训练池沿用首轮选出的 2,400 张 `train2017`，类别为行人、自行车、汽车、摩托车、公交车和卡车。500 张开发图沿用上一轮用途。4,500 张固定评估图排除开发集，早期已纳入全量验证报告，本轮结果是既有评估集复评。程序检查训练、开发与评估 ID 互不重叠。 [原始清单](../results/scale/split_manifest.json)

对训练池使用原始 COCO 标注的 `area`。小目标为面积不超过 32² px²，曝光统计的中目标为超过 32² 且不超过 96² px²，大目标为超过 96² px²。三个曝光区间互斥。COCOeval 的 AP 使用其默认面积区间和 crowd 规则。训练池统计剔除 crowd、其他类别和裁剪后空框，并逐图比对现有 YOLO 标签的各类计数。

A、B 都从同一个池均匀生成底层随机数，再映射到各自概率的区间，按有放回抽样。A 的图像权重全为 1。B 把含至少一个小目标的图权重设为 1.5，其他图为 1，允许的权重上限为 3。对三档候选 1.5、2、3，1.5 是预计小目标实例曝光增加至少 15% 的最低档。两组 300 步试跑在开发集检查抽样、续跑、导出和评分路径，随后冻结 1.5。 [池与共现矩阵](../results/sampling/pool.json) · [基线和试跑](../results/sampling/preflight.json) · [正式配置](../experiments/sampling.json)

每个种子内，A、B 使用相同初始模型参数、worker 种子、batch 16、FP32、AdamW、学习率曲线和 4,500 次更新。固定 640 训练，关闭 Mosaic、MixUp、CutMix 和 Copy-Paste。每轮抽 2,400 张，共 72,000 次图像曝光，每 750 步做开发验证。池内每张图权重为正。曝光按每次抽中图像的原始可用标注计数，面积维持 COCO 原坐标。采样会一起改变该图内其他大小和类别的曝光，因此也统计共现、唯一图像覆盖和重复比例。最终取第 4,500 步，统一用 640 ONNX 评分。

每个 batch 的文件名在进入模型前与冻结序列比对，实际图像 ID、优化步和学习率写入本地日志。断点每 150 步提交一次。续跑从已提交边界恢复优化器和原始抽样序列，另按种子与恢复轮数启动增强 worker，增强的随机序列可能与一口气完成不同。两组试跑都在 150 步主动中断，恢复后完成 300 步。

## 短复现

用 [CPU 环境](../README.md#快速运行) 执行下面的命令。它按公开的池重算实际抽样序列的哈希、曝光统计和配对 AP 差值，并重新绘制公开案例。

```powershell
.\.venv\Scripts\python.exe summarize_sampling.py --replay-public
```

使用公开报告指定的一份新训练 ONNX，可以在同一环境跑开发集推理。完整实验还需要原始训练数据和源 checkpoint。

```powershell
.\.venv\Scripts\python.exe evaluate_resolution.py --weights runs/sampling-study/sampling-2026-uniform/weights/selected.onnx --sizes 640 --split development --output runs/sampling-recheck
```

## 完整训练与评估

沿用 [第二轮数据和 CUDA 环境](scale-protocol.md)。新的目录可用 `prepare_scale_data.py --phase small` 准备这轮所需的图像和标注。源 `runs/scale-small/weights/selected.pt` 是第二轮 2,400 图选中的自训 checkpoint。实验入口校验其确切 SHA-256。重新训练能复现配方和流程，原始文件哈希还依赖 checkpoint 的版本和序列化内容。

```powershell
.\.venv\Scripts\python.exe sampling.py
foreach ($seed in 2026,2027) {
  foreach ($policy in 'uniform','small') {
    $name = "sampling-$seed-$policy"
    $run = "runs/sampling-study/$name"
    .\.venv-train\Scripts\python.exe train_scale.py small --config experiments/sampling.json --output runs/sampling-study --name $name --imgsz 640 --seed $seed --initial-weights runs/scale-small/weights/selected.pt --select-final --sampling $policy
    foreach ($split in 'development','evaluation') {
      .\.venv\Scripts\python.exe evaluate_resolution.py --weights "$run/weights/selected.onnx" --sizes 640 --split $split --output "$run/$split"
    }
  }
}
.\.venv\Scripts\python.exe summarize_sampling.py
```

训练中断后，给原训练命令追加 `--resume`。保留同一输出目录、配置和抽样策略。

AP 使用 COCOeval 的 bbox 口径，预筛分数 0.001、按类别 NMS IoU 0.70，模型每图最多 300 个框，再由 COCOeval 限制每图每类最多 100 个检测。误检、漏检和定位诊断使用固定分数 0.10 与 IoU 0.50，保留 COCOeval 的匹配及忽略规则。TP 平均 IoU 以各模型各自匹配成功的检测为样本，含不同实例组成。案例在固定集上选自种子 2026，比较 B 匹配而 A 漏检，以及 A 匹配而 B 漏检。优先选不同图像、漏检侧没有同类 IoU ≥0.50 候选的案例，再按匹配侧置信度、IoU 和标注 ID 排序。图中的候选 IoU 对应该标注，匹配状态由 COCOeval 的一对一分配决定。 [实测汇总及证据](../results/sampling/summary.json)

图 201934 的小汽车由 A 的未匹配候选（分数 0.151、IoU 0.470）变为 B 的匹配框（分数 0.497、IoU 0.530）。图 332351 的小行人在 B 的分数从 0.434 升至 0.450，IoU 从 0.630 降至 0.479，低于匹配门槛。两例使用同一张图、同一个真值框和相同显示尺度。 [案例几何图](../results/sampling/cases.svg)
