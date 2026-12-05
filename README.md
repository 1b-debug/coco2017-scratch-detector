# COCO 2017 从随机初始化训练边界框检测器

用 Ultralytics YOLO11n 网络结构，从同一组随机参数分别训练 2,400 张图和 12,000 张图，比较固定训练预算下道路六类目标的检测效果。两组都使用 384×384 输入和 **18,000 次优化更新**。

在同一套 **4,500 张 COCO `val2017` 图像**上，小组的六类 AP 为 **12.91**，大组为 **12.54**。大组的行人 AP 从 24.81 升到 26.20，小目标 AP 从 3.04 降到 2.44。这次增加数据并未提高整体 AP。每张训练图被使用的次数也随数据量变化，因此结论对应这两个固定子集和本次优化预算。

![两组从随机初始化训练的损失和开发集 AP 曲线](results/scale/learning.svg)

[快速运行](#快速运行) · [完整训练与评估](docs/scale-protocol.md) · [原始指标与训练用量](results/scale/summary.json) · [固定图像 ID](results/scale/split_manifest.json) · [首轮实验与旧版分辨率对照](docs/round1.md)

## 第三轮 · 小目标与训练分辨率

先固定上一轮 2,400 图自训模型的 ONNX，在 500 张开发图上只改变推理尺寸。指标以 AP 点展示。CPU 时延为预热后的单图预处理、ONNX 推理和后处理时间。

| 推理尺寸 | 六类 AP | 小目标 AP | 自行车 AP | 中位数 / P95 |
| --- | ---: | ---: | ---: | ---: |
| 384 | 16.51 | 3.97 | 4.77 | 32.36 / 37.23 ms |
| 640 | 15.43 | 7.26 | 3.59 | 80.75 / 94.96 ms |

图像 338219 的小行人在 384 下漏检，640 下的预测框与标注 IoU 达到 0.960。图像 292997 的汽车在 640 下定位 IoU 达到 0.961，却被分为卡车。图像 47585 的行人置信度升高，定位 IoU 从 0.394 降至 0.372。高分辨率带来了部分小目标的召回增益，分类和定位错误仍会影响 AP。 [开发集诊断](results/resolution/diagnosis/metrics.json) · [逐框案例](results/resolution/diagnosis/paired_cases.json)

训练对照用同一个自训 checkpoint 开始，在相同的 2,400 图上继续训练 4,500 次优化更新，分别采用 384 和 640 训练尺寸。所有最终权重使用统一的 640 推理尺寸，分别评估 500 张开发图和 4,500 张固定评估图。 [运行与划分说明](docs/resolution-protocol.md)

| 种子 | 训练尺寸 | 开发 AP | 开发小目标 AP | 开发自行车 AP | 固定评估 AP | 固定评估小目标 AP | 固定评估自行车 AP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2026 | 384 | 15.85 | 7.12 | 5.38 | 11.25 | 7.99 | 1.25 |
| 2026 | 640 | 19.38 | 7.77 | 6.40 | 14.77 | 7.36 | 2.70 |
| 2027 | 384 | 15.74 | 7.29 | 4.66 | 11.19 | 7.53 | 1.06 |
| 2027 | 640 | 19.34 | 7.64 | 6.27 | 14.74 | 7.81 | 2.26 |

在 4,500 张固定评估图上，640 训练让六类 AP 在两个种子下分别提高 **3.52** 和 **3.55** 点，自行车 AP 也都提高。小目标 AP 分别下降 0.64 点和提高 0.28 点，改善方向在两次实验中不同。四组均在 RTX 4060 Laptop GPU 上以 FP32 运行，384 组各用 14.81–16.65 分钟，640 组各用 19.99–21.65 分钟，含训练期间的开发验证。结果对应本次六类子集和续训预算。

![两个种子在固定评估集的尺寸对照](results/resolution/matched_evaluation.svg)

[训练损失和开发 AP 曲线](results/resolution/learning.svg) · [完整指标、权重哈希及逐轮日志目录](results/resolution) · [结构化汇总](results/resolution/summary.json)

准备好第二轮数据划分和 2,400 图模型后，在仓库根目录复跑固定权重的开发集推理对照。

```powershell
.\.venv\Scripts\python.exe evaluate_resolution.py --output results/resolution/diagnosis
```

## 同口径评测

评测采用 COCO 边界框规则。AP 平均 IoU 0.50 至 0.95 的精确率，表中按百分制呈现。最终评估的 4,500 张图排除了本轮用于选择 checkpoint 的 500 张开发验证图。这 4,500 张图曾出现在首轮的全量验证报告中。

| 权重来源 | 整体 AP | AP50 | 小目标 AP |
| --- | ---: | ---: | ---: |
| 本轮随机初始化，2,400 图 | 12.91 | 22.15 | 3.04 |
| 本轮随机初始化，12,000 图 | 12.54 | 21.54 | 2.44 |
| 首轮随机初始化，2,400 图、18 轮，按本轮口径重评 | 5.24 | 10.88 | 1.17 |
| Ultralytics 官方预训练权重，参考 | 33.83 | 50.41 | 6.70 |

| 权重来源 | 行人 | 自行车 | 汽车 | 摩托车 | 公交车 | 卡车 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 本轮 2,400 图 | 24.81 | 1.74 | 10.16 | 9.38 | 26.56 | 4.84 |
| 本轮 12,000 图 | 26.20 | 1.62 | 9.18 | 8.06 | 25.63 | 4.52 |
| 首轮重评 | 12.61 | 0.10 | 3.87 | 3.56 | 10.36 | 0.94 |
| 官方参考 | 44.60 | 19.56 | 26.07 | 35.54 | 56.09 | 21.14 |

首轮实测在全部 5,000 张验证图上得到 AP **5.70**，其中包含本轮的 500 张开发图。上表的 5.24 是同一份首轮权重在本轮 4,500 张清单上的重新评估。官方权重的训练数据、类别和训练预算与项目自训对照不同。 [首轮原始报告](results/scratch/metrics.json) · [首轮重评](results/scale/round1.json) · [官方参考评测](results/scale/official.json)

## 训练记录

| 训练子集 | 轮数 | 优化更新 | 训练与开发验证 | CUDA 张量峰值占用 | 选中 checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,400 图 | 120 | 18,000 | 53 分 16 秒 | 1,547 MiB | 第 120 轮 |
| 12,000 图 | 24 | 18,000 | 52 分 45 秒 | 1,508 MiB | 第 24 轮 |

两组均在 RTX 4060 Laptop GPU 上以 FP32 运行，batch 16，训练种子 2026。大组包含小组的全部图像。训练脚本使用 `YOLO('yolo11n.yaml')` 和 `pretrained=False`，两次首次优化前的参数 SHA-256 一致。两个数据加载清单均完整通过图像加载，大组有一张图的两条重复标签被加载器去重。

每 750 步在 500 张开发图上评估一次，按开发 AP 选出 checkpoint。短跑在第 5 步退出，读取 checkpoint 恢复优化器后跑到第 15 步。正式实验保留 PyTorch checkpoint、ONNX 和断点文件。 [小组逐轮数据](results/scale/small_epochs.csv) · [大组逐轮数据](results/scale/large_epochs.csv) · [小组审计日志](results/scale/small_audit.jsonl) · [大组审计日志](results/scale/large_audit.jsonl) · [断点验证日志](results/scale/pilot_audit.jsonl)

## 失败案例

下图为 12,000 张图模型的案例。按 0.10 的显示置信度和 0.50 的匹配 IoU 逐框诊断，AP 使用完整 COCO 评测设置。图中的框来自原始像素坐标。

![四个 COCO 验证案例的真值与预测框](results/scale/cases.svg)

- **低频类别。** 公交车在两个训练清单中分别有 424 和 1,246 个框，是两组的最低频类别。大组在图 357748 中将公交车识别为卡车，框 IoU 为 0.943。公交车的整体 AP 为 25.63，仍高于自行车和卡车。
- **漏检。** 两组在图 260925 上都没有给汽车产生达到显示阈值且与真值有重叠的框。该汽车的标注面积约 264,020 像素²，表明这类漏检也会发生在面积较大的目标上。
- **错分类。** 图 281929 中的自行车被大组识别成摩托车，IoU 为 0.963、置信度为 0.343。这个预测已经覆盖目标，错误出在类别判定。
- **定位偏差。** 图 177934 中的大组汽车预测类别正确，标注面积约 470 像素²。预测框与真值的 IoU 为 0.49997，略低于案例的匹配线，说明小目标对框坐标偏差较敏感。

[小组逐类诊断和案例坐标](results/scale/small_errors.json) · [大组逐类诊断和案例坐标](results/scale/large_errors.json)

## 快速运行

以下 PowerShell 命令使用 Python 3.11，从新环境验证标注转换、边界框坐标还原、学习率调度和 COCO AP。核心测试只用生成的小样本。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

准备完整数据和训练环境后，从仓库根目录运行以下命令。 [环境准备、断点恢复和评测步骤](docs/scale-protocol.md)

```powershell
.\.venv-train\Scripts\python.exe prepare_scale_data.py
.\.venv-train\Scripts\python.exe train_scale.py small
.\.venv-train\Scripts\python.exe train_scale.py large
.\.venv\Scripts\python.exe evaluate_scale.py --models small large
```

## 复试追问

1. 训练图从 2,400 增至 12,000 时，为什么用优化更新次数而非轮数做对照？两组每张图的平均使用次数如何变化？
2. 怎样从初始化哈希、500 张开发清单和 4,500 张评估清单验证两组实验设置？首轮的 5.70 为什么要在本轮清单上重评？
3. 图 281929 的框正确但类别错误，图 177934 的类别正确但 IoU 低于 0.50。如果只能改一处，你会如何分别验证改进分类和改进定位带来的变化？

## 实现与来源

项目代码负责 COCO 子集划分、标注转换、训练步数调度、checkpoint 审计、ONNX 推理预处理与解码、案例提取和作图。Ultralytics 提供 YOLO11n 网络与训练基础实现，ONNX Runtime 执行推理，COCO API 计算 AP。Codex 协助编写代码、运行实验、核对结果和整理文档。

[COCO 数据集与任务](https://cocodataset.org/#home) · [COCO 评测 API](https://github.com/cocodataset/cocoapi) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
