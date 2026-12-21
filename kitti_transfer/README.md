# COCO → KITTI Tracking 道路目标检测

[全量结果](../results/paired/tables.md) · [计数与摘要](../results/paired/receipts.json)

七段正式序列共 3,320 帧。汽车宏平均 AP50 的三组配对差为 +1.170、−2.006、+1.731，均值 +0.298。重采样 5 个地理组，95% 区间 [−0.481, +1.242]。两个方向均未达到预注册胜出条件。0018、0020 没有合格行人，表中保留误报计数。预训练模型的汽车 AP50 为 54.789，单列。

前 12 帧试跑复用下方 PyTorch 参考。行人命中 4 次、误报 2,244 次，汽车误报 1,016 次。低阈值只为排序，试跑不参与正式推断。

[预注册](protocol.md) · [计分](score.py) · [双后端核验](parity.py)

此处检验 COCO 六类自训模型迁移到左目图像后的二维 AP。定义见协议。跨域类别只保留汽车和行人。Cyclist 为人车组合，按协议在行人任务中忽略其区域。自训 TinyDet 和 YOLO11n 共用 12,000 图、3,000 更新、384 像素输入，官方预训练模型单列。旗舰的历史六类权重用于双目三维跟踪，两条实验有不同的模型和输入规格。

使用 Python 3.11 与 COCO 评测 CPU 环境。依条款获取[KITTI 跟踪](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)训练左彩图与标签，使用配套跟踪仓库的划分文件，保留原始 LF 字节。自行生成 paired-v1 模型，官方 YOLO11n ONNX 摘要见 `__main__.py`。复用前核实上游授权，输入、检查点和逐帧结果留在本地。

## 在检测仓库根目录执行

历史逐帧复算会校验协议文件本身。若持有原始运行目录，请另行检出 `423217081f32c0f3393dd8d66f80d1ddb69e5ee5` 并遵守 .gitattributes 的换行约定。原协议 SHA-256 为 `b95cb50c45337b75694b55e4c13be75b3eb152146cf60784d8625469d309d63f`。本版中文译文改变了文件摘要，新评测请用新目录。公开汇总复算仍在当前版本运行 `python replay_public.py`。

示例按技术仓库并列、父目录上层存放共享数据与实验目录、官方模型单独存放的结构编写，独立检出时调整路径。

```text
python -m pytest -q kitti_transfer
python -m kitti_transfer pilot ../../data/kitti/training ../robust-multisensor-tracking/configs/split.json ../../experiments/coco-v1 ../../../coco2017/weights/yolo11n.onnx ../../experiments/transfer-pilot/new
```

冻结后将 pilot 改成 evaluation 并指定新目录。七个模型各处理七条完整序列。重复命令会核验已完成配对，在新尝试文件中续跑缺项。同一目录只能有一个写入进程。追加 `--replay` 从预测和标签复算，核查预测摘要和评分，不重跑预处理与检测。试跑估算 CPU 需 15 至 35 分钟，含读图、压缩和评估，受并发影响。磁盘余量下限外预留 1 GiB。

`summary.json` 的 results 按序列列出 AP50、AP75、有效真值、命中、漏检、误报、忽略和无效预测。另含种子 17、29、43 的配对差、空序列、舍弃抽样数和区间。空 AP 不计作零。0.001 分数下限用于精确率与召回率曲线，误报总数不能代表部署阈值表现。

## 开发实测

两后端对 12 帧的行人 AP50 均为 8.587 点，两个阈值下的计数和 AP 均相同。

```sh
python -m kitti_transfer.metric_parity ../../experiments/coco-v1/coco-v1-tiny-12000-s17/final.onnx ../../data/kitti/training ../../experiments/transfer-pilot/reference02
```

序列 0000 前 12 帧只有 4 个符合本协议的行人真值实例，没有合格汽车真值。汽车 AP 返回空值，三组仍列出误报。两次试跑及第二次的离线复算均保留这些计数。样本过少，不能据此排列模型优劣。开发运行的 12 帧累计推理耗时分别为 TinyDet 0.201 秒、自训 YOLO11n 0.344 秒、官方 YOLO11n 0.302 秒。未预热，排除文件读取，不能与正式 COCO 计时合并。

核验工具读取完整训练检查点，只可用已审计的原版文件。第一条命令在训练环境用 CPU PyTorch，第二条在装有 SciPy 的 CPU ONNX 环境。输出目录含非公开图像张量。

```text
python -m kitti_transfer.parity torch ../../experiments/coco-v1/coco-v1-tiny-12000-s17 ../../data/kitti/training ../../experiments/transfer-pilot/new-reference
python -m kitti_transfer.parity onnx ../../experiments/coco-v1/coco-v1-tiny-12000-s17 ../../data/kitti/training ../../experiments/transfer-pilot/new-reference
```

两次独立核验报告一致。12 个预处理张量完全相同。原始检测头、角点像素与分数最大绝对误差依次为 1.3352e−5、6.1036e−5、5.3645e−7。3,600 个匹配预测类别一致，两项排名互换，需按匹配与容差核对。
