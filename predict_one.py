"""Standalone 384-pixel ONNX inference for a paired, six-class model."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from prefix_inference import PairedDetector
from training_pool import digest


def predict(weights: Path, image: Path, minimum: float) -> dict:
    if not 0.001 <= minimum <= 1:
        raise ValueError("threshold must lie in [0.001,1]")
    if not weights.is_file() or not image.is_file():
        raise FileNotFoundError("provide a paired 384 ONNX endpoint and a local image")
    frame = cv2.imdecode(
        np.frombuffer(image.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if frame is None:
        raise ValueError("image decode failed")
    detector = PairedDetector(weights)
    boxes = detector.predict(frame)
    if not np.isfinite(boxes).all():
        raise ValueError("invalid coordinates")
    return {
        "sha256": digest(weights),
        "height": frame.shape[0],
        "width": frame.shape[1],
        "detections": [
            {"xyxy": r[:4], "score": r[4], "class": detector.names[int(r[5])]}
            for r in boxes
            if r[4] >= minimum and r[2] > r[0] and r[3] > r[1]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--minimum", type=float, default=0.1)
    try:
        print(json.dumps(predict(**vars(parser.parse_args())), allow_nan=False))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
