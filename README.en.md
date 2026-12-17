# TinyDet on COCO 2017

[中文](README.md) · [Reproduction](docs/reproduce.md) · [All scores and cases](results/paired/tables.md) · [Rights](LICENSE.md)

## Does a finer detection head improve small-object AP?

[TinyDet](tinydet/model.py) is a PyTorch detector built here. Every row starts with random parameters. Each of three seeds gets 3,000 updates at 384 pixels and 48,000 image exposures. Scores are six-class means on 4,500 previously used validation images, in AP points. P50 averages the three CPU medians. The separate official COCO-pretrained YOLO11n scores **33.833 AP** after 80-way decoding and filtering to six categories. Its training budget differs.

|模型 / Model|训练图 / Images|AP|AP small|P50 ms|
|---|---:|---:|---:|---:|
|TinyDet|2,400|1.751|0.366|34.330|
|TinyDet|12,000|2.830|0.889|24.409|
|YOLO11n|12,000|3.971|0.778|36.589|
|TinyDet + stride 4|12,000|2.954|0.810|54.703|
|TinyDet + depthwise|12,000|0.905|0.204|32.708|
|TinyDet + both|12,000|0.983|0.194|61.244|

More unique images gained 1.079 AP. The stride-4 head gained 0.124 overall AP but lost 0.078 small AP. Its paired small-object changes of −0.395, +0.210 and −0.050 miss the [registered target](docs/paired-v1.md). At seed 17 it recovered a person in development image 3255 and lost a car in 17627. More hits at one threshold can coexist with worse ranking across thresholds. Depthwise layers reduced parameters from 972,369 to 172,625 but missed the speed target. Concurrent CPU workloads limit timing comparisons.

On seven [KITTI sequences](kitti_transfer/protocol.md), TinyDet minus scratch YOLO11n gave +0.298 macro Car AP50 with a geographic bootstrap interval of [−0.481, +1.242]. Seed differences changed sign. Neither direction met the predeclared rule. This is an internal 2D metric.

## Quick check

![Small-object AP change by seed when adding a stride-4 head](results/paired/small.svg)

Use Python 3.11 in a clean environment. The second command rebuilds paired statistics from bundled receipts. The last needs the extracted weights and a local COCO image. Expect one person near 0.568. Install [CPU PyTorch](docs/reproduce.md) to include the network tests.

```sh
python -m pip install -r requirements-check.txt
python replay_public.py
python -m pytest -q tests kitti_transfer
python predict_one.py tiny-12000-s17.onnx data/val2017/000000003255.jpg --minimum 0.55
```

## Previous studies

See the [historical Chinese report](README.md) for YOLO11n experiments with different schedules, checkpoint selection, input resolution and resampling. Keep those results separate. The 500 development and 4,500 evaluation images have both been used before. The current results describe short-budget learning on six road categories. They do not predict convergence, performance on all 80 classes or readiness for road deployment.
