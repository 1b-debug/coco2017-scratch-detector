# Rights, data and contributions · 权利、数据和贡献

Reviewed 2026-12-17. 1b-debug retains rights in original material where applicable. This notice supplies attribution and grants no additional license beyond applicable law and GitHub's terms. Confirm permissions before reuse. Third-party terms continue to govern their respective components.

1b-debug 保留原创内容的相关权利。公开展示遵循 GitHub 服务条款，其他用途请事先核实授权。原始图像、标注、上游模型与第三方库各自适用其来源条款。

|来源 / Source|版本与用途 / Use|公开范围 / Distribution|
|---|---|---|
|[COCO Consortium](https://cocodataset.org/#termsofuse)|2017 train + val, annotations under CC BY 4.0, images subject to individual terms|Split IDs, derived metrics, image and annotation IDs, schematic case diagnostics. Obtain images and annotations from COCO.|
|[KITTI](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)|Tracking training sequences, CC BY-NC-SA 3.0, Geiger et al.|Sequence IDs and numerical measurements for research. Obtain pixels and labels from the source.|
|[Ultralytics](https://github.com/ultralytics/ultralytics)|8.4.60, YOLO11n baseline, AGPL-3.0 or commercial terms|No YOLO weights, converted exports, vendor sources or training checkpoints in this release. Obtain the dependency and official weights from upstream under applicable terms.|
|[PyTorch](https://github.com/pytorch/pytorch) + [torchvision](https://github.com/pytorch/vision)|2.8.0 + 0.23.0, BSD-style|Training and CPU reference checks, installed separately.|
|[OpenCV](https://github.com/opencv/opencv), [ONNX](https://github.com/onnx/onnx), [ORT](https://github.com/microsoft/onnxruntime), [COCOeval](https://github.com/cocodataset/cocoapi)|OpenCV 5.1.0.95 and ONNX 1.16.2 Apache-2.0, ORT 1.24.4 MIT, pycocotools 2.0.10 BSD-style|Preprocessing, serialization, execution and scoring. Dependencies installed separately.|

TinyDet's architecture, matching, losses, training, transfer evaluation and reproducibility tooling were implemented for this project with Codex assistance. Codex also executed experiments and drafted documentation. YOLO11n and its native loss come from Ultralytics. The TinyDet family started from random tensors. Its standalone model exports contain learned tensors and network operations. They exclude optimizer state, raw data and YOLO parameters. The training and deployment examples assume research use and do not establish road safety.
