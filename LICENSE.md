# 权利、数据与实现范围

2026-12-17 核对。本说明不另授许可。

1b-debug 保留原创内容的相关权利。公开展示遵循 GitHub 服务条款，其他用途请事先核实授权。原始图像、标注、上游模型与第三方库各自适用其来源条款。

|来源|版本与用途|公开范围|
|---|---|---|
|[COCO Consortium](https://cocodataset.org/#termsofuse)|2017 训练和验证集，标注 CC BY 4.0，图像各有条款|只提供划分编号、衍生指标、图像和标注编号、案例示意及统计视频。原图和标签自行取得。|
|[KITTI](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)|Geiger 等，跟踪训练序列，CC BY-NC-SA 3.0|仅研究用序列编号与数值，原图和标签自行取得。|
|[Ultralytics](https://github.com/ultralytics/ultralytics)|8.4.60，YOLO11n 基线，AGPL-3.0 或商业条款|不含其权重、转换导出、上游源码或训练检查点，依上游许可自行取得。|
|[PyTorch](https://github.com/pytorch/pytorch) 与 [torchvision](https://github.com/pytorch/vision)|2.8.0 与 0.23.0，BSD 类许可|训练与 CPU 核验，另行安装。|
|[OpenCV](https://opencv.org/)、[ONNX](https://github.com/onnx/onnx)、[ORT](https://github.com/microsoft/onnxruntime)、[COCOeval](https://github.com/cocodataset/cocoapi)|OpenCV 5.1.0.95 和 ONNX 1.16.2 为 Apache-2.0，ORT 1.24.4 为 MIT，pycocotools 2.0.10 为 BSD 类许可|预处理、序列化、推理与计分，另行安装。|

项目代码包括 TinyDet 结构、匹配、损失、训练、迁移评测与复现工具。YOLO11n 和原生损失来自 Ultralytics。TinyDet 随机初始化，独立模型导出含学习张量与网络运算，无优化器、原始数据或 YOLO 参数。示例仅供研究，不能证明道路安全。
