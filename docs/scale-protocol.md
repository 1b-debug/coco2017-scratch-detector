# COCO 2017 数据规模对照

沿用 Ultralytics YOLO11n 网络结构，比较同一初始化及优化预算下使用 2,400 和 12,000 张训练图的结果。两组类别均为行人、自行车、汽车、摩托车、公交车和卡车，输入均为 384×384。 [固定训练配置](../experiments/scale.json)

## 数据分工与 checkpoint 选择

| 来源 | 图像数 | 用途 |
| --- | ---: | --- |
| `train2017`，首轮固定子集 | 2,400 | 小组训练 |
| `train2017`，包含上述子集 | 12,000 | 大组训练，新增图像使用种子 2027 |
| `val2017`，首轮开发子集 | 500 | 每 750 个优化更新测 AP50–95，选择最高分，平分取较早 checkpoint |
| `val2017`，排除上述 500 张 | 4,500 | 在训练结束后固定评测，曾纳入首轮的 5,000 张验证报告 |

训练种子为 2026。小组每轮 150 个优化更新，训练 120 轮；大组每轮 750 个更新，训练 24 轮。两组均完成 18,000 次优化更新，batch 16，每 750 步同时验证。学习率按优化步调度，前 400 步线性升至 `0.0018`，之后余弦退火至 5%。最后 3,750 个更新关闭 Mosaic，两个组在第 14,250 步采用同一分界。两组的训练图重复次数不同，抽样得到的类别比例也可能不同。结论对应这批数据、这组初始参数和固定训练预算。

`YOLO('yolo11n.yaml')` 从网络配置建立随机权重，`pretrained=False`。`weights/yolo11n.onnx` 则由 Ultralytics 官方训练好的权重导出，仅作为非等预算的参考。最终评测给四份权重用相同的 ONNX 推理和 COCOeval 设置。官方模型原有类别多于六类，保留这六类预测后评分。

## 快速检查

以下示例使用 Windows PowerShell 和 Python 3.11。核心测试使用内存里的检测张量和小型标注，不需要 COCO 图像、权重或 GPU。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 完整训练

```powershell
py -3.11 -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-train\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv-train\Scripts\python.exe prepare_scale_data.py
.\.venv-train\Scripts\python.exe train_scale.py small
.\.venv-train\Scripts\python.exe train_scale.py large
```

每个 run 保留逐轮日志，原子替换 `weights/resume.pt` 并保存按开发 AP 选出的 `weights/selected.pt`。训练成功时自动导出 `selected.onnx`。`--resume` 将本地 checkpoint 连同优化器步数恢复到同一 run 下，Ultralytics 的序列化格式会压缩部分参数和优化器张量，恢复后的训练保证优化步数衔接，数值轨迹可能变化。已完成 run 可用 `--output` 指定新的目录复跑。

用 80 张训练图、40 张开发图验证恢复。首条命令在第 5 个更新后有意以状态码 75 退出。第二条从第 5 步恢复到第 15 步。

```powershell
.\.venv-train\Scripts\python.exe train_scale.py pilot --interrupt-after-epoch 1
.\.venv-train\Scripts\python.exe train_scale.py pilot --resume
```

## 固定验证评测

复现首轮自训参考时，先按仓库首轮文档生成 `runs/scratch/weights/best.onnx`。官方参考用 `export_model.py` 单独准备。只评估新训练对照时可选择 `--models small large`，四个模型的汇总需要四份评测 JSON。

```powershell
.\.venv\Scripts\python.exe evaluate_scale.py --models small large round1 official
.\.venv-train\Scripts\python.exe summarize_scale.py
```

AP 使用 COCO bbox 规则，IoU 从 0.50 到 0.95，COCOeval 每图每类最多 100 个检测。模型推理用 0.001 置信度门槛、0.70 NMS IoU，最多保留 300 个框。错误案例使用独立的 0.10 显示阈值和基于重叠的逐框诊断。匹配、漏检、定位偏差、错分类是案例诊断规则，与 AP 所用的全局排序评测各有用途。
