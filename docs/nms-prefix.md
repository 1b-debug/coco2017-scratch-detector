# TinyDet 前缀抑制

在调用端使用 `from prefix_inference import PairedDetector`。原始 `paired_inference.PairedDetector` 仍可独立运行。单输出 YOLO 走原有解码器。

## 为什么允许提前结束

OpenCV 5.1.0 对分数降序排列的候选执行贪心抑制。每次都向同一个 NMSBoxesBatched 传递全部框、分数与类别，保持类别偏移、平分时的输入顺序和浮点运算。仅将内部处理前缀设为 512。任意候选的去留只取决于此前保留的候选，因此一旦有 300 个幸存者，后续候选不会改变这 300 个框及其排序。若不足 300 就将前缀翻倍并从头计算，直至调用无限制版本。密集重叠时可能比一次完整调用更慢。升级 OpenCV 后应重新检验排序和抑制行为。

## 开发诊断

Python 3.11.7、OpenCV 5.1.0、NumPy 2.4.6、ONNX Runtime CPU 1.24.4。种子 17，训练图 12,000 张，输入 384。每组取按编号排序的前十张开发图，两实现各用首图预热一次，交替调用。批量 1，ORT 四线程，OpenCV 单线程。计时含补边、模型和后处理，不含读图。存在 CPU 并发负载，样本量小，独立于正式测速。

| 组别 | 完整 P50 / P95 ms | 前缀 P50 / P95 ms |
|---|---:|---:|
| tiny | 76.38 / 103.61 | 18.09 / 20.64 |
| light | 74.68 / 103.58 | 14.06 / 16.32 |
| small | 1427.08 / 1728.36 | 40.83 / 43.49 |
| joint | 1552.46 / 1907.49 | 31.22 / 36.15 |

40 组配对预测共 12,000 行框。未四舍五入的有序 JSON 列表 SHA-256 逐图一致。两个重复运行也一致，表中为整理导入顺序后的第二次运行。这些开发图不能证明整个验证集的逐框等价。结构速度比较应统一后处理实现。

## 验证

40 组配对预测的分数、类别与顺序全部一致。前缀推导要求排序和类别偏移相同。高分候选被大量抑制时须回退完整计算。五项测试覆盖平分、密集重叠和分数边界等 22 种设置。

```sh
python -m unittest discover -s tests -p test_nms_prefix.py -v
```

本地对照时向两个 TinyDet ONNX 解码器传入同一 BGR 图像。

```python
from paired_inference import PairedDetector as Reference
from prefix_inference import PairedDetector as Prefix

def check(weights, images):
    full, fast = Reference(weights), Prefix(weights)
    for image in images:
        if full.predict(image) != fast.predict(image):
            raise ValueError("prediction mismatch")
```
