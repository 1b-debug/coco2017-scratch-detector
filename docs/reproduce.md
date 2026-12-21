# TinyDet · 复现与边界

[首页](../README.md) · [预注册](paired-v1.md) · [评分记录](../results/paired/receipts.json)

## 网络与公式

TinyDet 使用残差骨干、由粗到细的特征金字塔和分开的分类与框回归分支。选择让 $|\log_2(\sqrt{wh}/(4s))|$ 最小的步长 $s$，分配中心格与每个轴方向上更近的邻格，冲突按中心距离稳定排序。令 $g$ 为格坐标、$u$ 为中心输出、$v$ 为尺寸输出，中心为 $s(g+2\sigma(u)-0.5)$，宽高为 $4s\exp(\mathrm{clip}(v,-7,5))$。坐标是半开像素边界。增加步长 4 分支以增加小框匹配位置。把空间卷积拆成逐通道卷积和逐点卷积以减少参数。

正样本数为 $N$，批量为 $B$ 时，损失为

$$L=\frac{5\sum_{+}(1-\mathrm{GIoU})+\sum_{+}\mathrm{BCE}_{cls}+\sum_{all}(p-y)^2\mathrm{BCE}_{obj}}{\max(N,B)}.$$

$p$ 为目标存在概率，$y$ 为二元标签，分类 BCE 使用独热标签。步长 4 增加计算量，深度可分离卷积仍有访存与启动开销。YOLO11n 采用原生损失，因此比较的是相同样本曝光下的系统表现。参见[模型](../tinydet/model.py)、[匹配与损失](../tinydet/loss.py)、[解码与抑制](../tinydet/boxes.py)、[前缀验证](nms-prefix.md)。

## CPU 复算

Windows x64、Python 3.11.7。仓库根目录下使用独立环境，先安装[检查依赖](../requirements-check.txt)，再装 CPU PyTorch 运行网络测试。CUDA 训练与 DirectML 环境分开。公开复算从 38 份评分记录和 49 份序列摘要计算配对差与重采样区间并核对表格，不重新训练或逐图评分。

```sh
python -m pip install -r requirements-check.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m ruff check .
python -m pytest -q tests kitti_transfer
python replay_public.py
```

单图推理使用 TinyDet 自训导出和自行取得的 COCO 验证图。缺文件会返回明确错误，不能用预训练文件代替。显示阈值 0.55 只用于这一示例。发布包 `tinydet-384-release.zip` 中的 NPZ 保存同名 PyTorch state_dict 张量，读取时关闭 pickle。种子 17 的 12k ONNX SHA-256 为 `078d1ce028ff06607a1c5e7c73cd0d41b873dbd34886a248e7fda078071ec295`。如自行训练，文件名为训练目录下的 final.onnx。

```sh
python predict_one.py tiny-12000-s17.onnx data/val2017/000000003255.jpg --minimum 0.55
```

预期一个行人，分数 0.5679，xyxy 约为 (232.32, 313.62, 254.89, 359.08)。缺图或模型时退出码为 2。NPZ 和 ONNX 均无优化器，不能续训。

## 完整实验

1. 训练使用 [历史环境说明](scale-protocol.md) 中 CUDA 12.6 对应的 PyTorch 2.8.0、torchvision 0.23.0，Ultralytics 8.4.60、NumPy 2.4.6、OpenCV 5.1.0.95、ONNX 1.16.2、protobuf 7.36.2。使用单张 RTX 4060 Laptop GPU，FP32、批量 16。另做一份 Git 检出，固定到 `5bbc821112aa5e327ee0ce70c7f0aaec641304f7`，以 LF 检出该旧版本，保持工作树干净。当前版本用于 CPU 评测。
2. 按来源条款取得 COCO 2017 验证图和训练、验证标注。在当前版本依照[数据准备](scale-protocol.md)执行 prepare_data.py 和 `prepare_scale_data.py --phase all`。保留两套验证划分，数据置于冻结目录外。下列训练命令在冻结目录执行，按相邻路径从规模实验构建新的 384 像素 RGB 池或复用已核验池。按[六组和三个种子](../experiments/paired-v1.json)替换变体、数量、种子和输出名，各一次。仅同配置中断且末次指针通过核验时加 `--resume`。
3. 在当前检出环境用 CPU 运行评测。下方示例为一个训练终点。每组分别用 development 和 evaluation 两个划分，目录名同步改变。官方参照单独用 `export_model.py` 生成动态 ONNX，传入 `--official`，目录名为 official-development 和 official-evaluation。图像预处理、推理及解码计时采用 ORT 1.24.4 四线程、批量 1、12 次预热，读图另计。冷启动含建模、首图读取与首次预测。并行负载变化影响延时。AP 用 COCOeval bbox、阈值 0.001、NMS IoU 0.70、最多 300 个候选。开发集首例的筛选条件见[审计记录](paired-results.md)。
4. 各评测命令追加 `--replay`，校验原权重、标签、划分与预测摘要并重跑 COCOeval。当前版本[汇总记录](paired-results.md)，独立运行[KITTI 迁移](../kitti_transfer/README.md)。官方 ONNX 摘要不同需另建协议与输出目录，禁止复用缓存。将本地汇总 JSON 和迁移摘要传给 `replay_public.py --pack`，使用新目录重建公开表。

冻结版本的单组训练命令

```sh
python training_pool.py ../data/scale ../coco384-v1
python train_paired.py ../coco384-v1 experiments/paired-v1.json ../coco-v1/coco-v1-tiny-12000-s17 --variant tiny --count 12000 --seed 17
```

当前版本的单划分 CPU 评测命令

```sh
python evaluate_paired.py ../data ../coco-v1/coco-v1-tiny-12000-s17/final.onnx ../coco-eval-prefix-v1/coco-v1-tiny-12000-s17-evaluation --split evaluation --prefix
```

## 规模边界

`python scale_cost.py data/annotations_trainval2017.zip` 按原图边界裁剪，排除 crowd 和无效框，统计六类正样本来源。实测 70,082 张至少含一个合格框。下表估算的是未压缩 RGB 缓存和 48,000 张次的可见图数。四遍预算仅供外推。第一级实跑了 20 遍，其余实跑见[训练表](../results/paired/tables.md)。

|训练池|RGB GiB|3,000 步独立图数|至少四遍所需步数|AP|
|---|---:|---:|---:|---:|
|2,400|0.989|2,400|600|1.751|
|10,000|4.120|10,000|2,500|—|
|12,000|4.944|12,000|3,000|2.830|
|30,000|12.360|30,000|7,500|—|
|70,082|28.873|48,000|17,521|—|
|118,287|48.733|48,000|29,572|—|

12,000 图 TinyDet 的 GPU 峰值分配 546.6 MiB，单次耗时中位数 319.9 秒。批量、输出尺寸与单步成本不变时，30,000 图跑四遍每种子约 800 秒，后两档约 1,868 和 3,153 秒。未计下载、验证与 JPEG 存储。全量图会改变负例分布，80 类需调整检测头并重测显存。

30,000 张具备硬件可行性。现有 12,000 张对照已经增加 9,600 个独立图像 ID。增加一级依旧复用同一旧验证集，不能给主假设增加独立验证。读完复评结果后追加训练也违反本轮预注册停止规则。80 类会改变研究对象和类别映射。因此本轮不追加训练，表中空值均为未测。
