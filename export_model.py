"""Export the official pretrained YOLO11n checkpoint to dynamic FP32 ONNX."""

import os
from pathlib import Path


def main():
    project_dir = Path(__file__).resolve().parent
    config_dir = project_dir / ".ultralytics"
    config_dir.mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    from ultralytics import YOLO

    weights = project_dir / "weights" / "yolo11n.pt"
    weights.parent.mkdir(exist_ok=True)
    YOLO(str(weights)).export(format="onnx", dynamic=True, opset=17, simplify=False, device="cpu", imgsz=640)


if __name__ == "__main__":
    main()
