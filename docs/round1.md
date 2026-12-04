# COCO 2017 首轮实验记录

[返回项目首页](../README.md)

用 YOLO11n 网络结构从随机初始化训练道路相关的六类目标。固定 `train2017` 子集，训练每轮用独立的 `val2017` 子集监控。最终以相同输入尺寸与 COCO 官方评测流程比较自训权重和 Ultralytics 官方预训练权重。

## 数据与训练

训练子集包含 2,400 张，来自 `train2017`。训练过程验证集包含 500 张，来自 `val2017`。固定种子 2026，先为较稀有类别预留样本，再从含有效目标的图片中抽样。类别为行人、自行车、汽车、摩托车、公交车和卡车。训练标签由 COCO `xywh` 标注转换为归一化中心坐标和宽高，过滤 `iscrowd` 并将框裁剪到图像范围。最终评测使用全量 5,000 张验证图像，按相同六类评分。其中 500 张也用于训练过程中选择 checkpoint，所以最终分数是验证集分数。

训练脚本用 `YOLO('yolo11n.yaml')` 建立架构，并显式设定 `pretrained=False`。随机种子 2026，在 RTX 4060 Laptop GPU 上实际训练 18 轮，输入 384×384，batch 16，AdamW，基础学习率 0.003，权重衰减 0.0005，预热 2 轮，Mosaic 概率 0.8，最后 3 轮关闭 Mosaic。使用 FP32。运行中记录首次优化前的参数摘要和产出 checkpoint 的 SHA-256。

## 训练曲线

![18 轮训练的损失和验证子集 AP](../results/scratch/learning.svg)

训练过程使用的 500 张验证图上，AP50–95 从第 1 轮的 0.07 提升到第 18 轮的 6.99。曲线中的 AP 按 0–100 显示。训练细节和原始记录见 [初始化与权重哈希](../results/scratch/training.json)、[逐轮结果](../results/scratch/history.csv) 和 [固定子集清单](../results/scratch/split_manifest.json)。

## 全量验证集实测

两份权重都在 `val2017` 的全部 5,000 张上推理，输入为 384×384，同六类按官方 `COCOeval` 评分。表中 AP 按 0–100 显示。

| 权重 | 整体 AP | AP50 | 小目标 AP |
| --- | ---: | ---: | ---: |
| 本项目随机初始化，18 轮 | 5.70 | 11.70 | 1.08 |
| Ultralytics 官方权重，参考基线 | 34.13 | 50.94 | 7.20 |

自训模型在这一训练预算下学到了定位和分类，指标仍低于官方参考。训练子集类别不均衡，例如行人标注 9,384 个、公交车 424 个。两份权重的训练数据规模、类别范围和训练预算也不同。完整结果见 [全量评测 JSON](../results/scratch/metrics.json)。

12 张对照图在本地生成，按共同检出、单侧检出和共同漏检分组。[案例索引](../results/scratch/example_index.json) 记录了原始图和标注编号。图 785 的近处滑雪者，两份权重都产生了匹配框。图 139 的室内行人处在餐桌和椅子旁，官方权重检出，自训权重在可视化使用的 0.25 置信度及 0.50 IoU 下未匹配。AP 计算则使用 0.001 置信度下限和官方多 IoU 阈值规则。

## 在 Windows 复现

```powershell
py -3.11 -m venv .venv-train
.\.venv-train\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv-train\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv-train\Scripts\python.exe prepare_data.py
.\.venv-train\Scripts\python.exe prepare_training.py
.\.venv-train\Scripts\python.exe train_scratch.py --smoke
.\.venv-train\Scripts\python.exe train_scratch.py
.\.venv-train\Scripts\python.exe report_training.py

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-train\Scripts\python.exe export_model.py
.\.venv\Scripts\python.exe evaluate_scratch.py
```

冒烟训练用 80 张训练图像与 40 张验证图像跑一轮。正式运行本地生成 `runs/scratch/weights/best.pt`、`last.pt` 与 `best.onnx`。重新训练可用 `--name` 指定新的运行目录，评测用 `--scratch` 指向该运行的 ONNX。检测样例在本地 `results/scratch/examples/` 生成，蓝色虚线框是人工标注，橙框是预测；`index.json` 记录所选图片编号。权重和 COCO 图像通过官方来源与复现脚本取得。

## 既有预训练参考基线

在 RTX 4060 Laptop GPU 上使用 ONNX Runtime DirectML，对 `val2017` 的全部 5,000 张图像逐张推理。AP 按 0–100 显示。

| 输入尺寸 | 整体 AP | AP50 | 小目标 AP | 中目标 AP | 大目标 AP | 每图中位耗时 | 每图 P95 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640×640 | 38.73 | 54.24 | 19.53 | 42.46 | 56.12 | 15.52 ms | 23.86 ms |
| 960×960 | 38.07 | 55.74 | 25.55 | 44.19 | 47.71 | 30.67 ms | 47.42 ms |

960×960 的小目标 AP 提升 **6.02 点**，整体 AP 下降 **0.66 点**，每图中位耗时约为 640×640 的 **1.98 倍**。大目标 AP 从 56.12 降至 47.71。原始数值、推理配置和模型哈希见 [metrics.json](../results/metrics.json)。

### 既有基线评测设置

- 使用 `instances_val2017.json` 的 80 类目标框和官方 `COCOeval` 的 `bbox` 评测。AP 汇总 IoU 0.50–0.95 的结果，APₛ 统计原图中小面积目标的结果。
- 两组使用相同权重、图像、设备、FP32 精度和后处理。图像等比例缩放后填充至指定尺寸，每张图分别以两种尺寸进行推理，先运行的尺寸逐图交替。
- 每种尺寸预热 12 次。耗时从已解码图像开始，到预测框转至 CPU 为止，包含预处理、前向和后处理。磁盘读取、COCO 格式转换和评测在计时区间之外。
- 可视化只展示被选中的类别。蓝色虚线框是真实标注，橙框是置信度至少 0.25 的预测框。同类预测与蓝框的 IoU 达到 0.50 时，图中标记为 `matched`。AP 评测使用脚本内设定的 0.001 置信度下限。

### 复现既有的分辨率对照

使用 Python 3.11，在项目目录打开 PowerShell。项目目录已有导出的 `weights/yolo11n.onnx` 时，可直接运行以下命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe benchmark.py --device dml
```

`prepare_data.py` 准备验证图像并提取边界框标注。也可以把官方下载的 `val2017.zip` 和 `annotations_trainval2017.zip` 直接放进 `data/`，再运行脚本校验和解压。首次验证可用 `benchmark.py --limit 50`。`--device cpu` 可使用 CPU。

从其他电脑或源代码副本复现时，可在单独的 Python 环境安装 PyTorch、`ultralytics==8.4.60` 和 `onnx==1.16.2`，然后执行 `export_model.py`，由 Ultralytics 下载官方 YOLO11n 权重并导出动态 ONNX。

## 既有基线输出

| 文件 | 内容 |
| --- | --- |
| `results/metrics.json` | AP、APₛ、延迟中位数和 P95，以及硬件、版本和权重 SHA-256 |
| `results/predictions_640.json`、`results/predictions_960.json` | 官方 COCO 边界框格式的预测 |
| `results/examples/` | 960 恢复检出、960 漏检以及两种尺寸均漏检的对照图，`index.json` 记录 COCO 图像编号和来源 |

## 实现与来源

项目内实现了子集选择、标注转换、初始化记录、图像缩放与填充、解码输出、按类别去重、原图坐标还原和案例导出。Ultralytics 提供 YOLO11n 架构、损失和训练过程，ONNX Runtime 负责模型前向，COCO API 负责 AP 计算。Codex 协助编写、运行、核验代码与文档。

## 面试追问

1. `prepare_training.py` 如何把 COCO 像素坐标的左上角和宽高转换为训练标签？为什么先裁剪再归一化？
2. `train_scratch.py` 哪些配置和日志能证明权重从随机参数开始？导出的 ONNX 来自哪个 checkpoint？
3. `evaluate_scratch.py` 为什么要同时对齐类别、图像和输入尺寸？怎样解释 AP50 与 AP50–95 差距？

[COCO 数据集](https://cocodataset.org/#download) · [COCO 评测说明](https://cocodataset.org/dataset/detection-eval.htm) · [YOLO11 模型说明](https://docs.ultralytics.com/models/yolo11/) · [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)
