"""Recompute pilot AP and counts on CPU for the two decoding paths."""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from detector import letterbox
from prefix_inference import PairedDetector
from .score import MAP, labels, score


def compare(weights: Path, data: Path, references: Path) -> dict:
    detector = PairedDetector(weights)
    truth = labels(data / "label_02/0000.txt", 12)
    pairs = {"torch": [], "onnx": []}
    for i in range(12):
        image = cv2.imread(str(data / "image_02/0000" / f"{i:06}.png"))
        if image is None:
            raise ValueError("missing KITTI pilot frame")
        tensor, scale, left, top = letterbox(image, 384)
        with np.load(references / f"{i}.npz") as ref:
            np.testing.assert_array_equal(tensor, ref["tensor"])
            pred = ref["pred"].copy()
        pred[:, [0, 2]] = np.clip((pred[:, [0, 2]] - left) / scale, 0, image.shape[1])
        pred[:, [1, 3]] = np.clip((pred[:, [1, 3]] - top) / scale, 0, image.shape[0])
        for name, rows in (("torch", pred.tolist()), ("onnx", detector.predict(image))):
            pairs[name].append(
                [
                    r[:5] + [MAP[detector.names[int(r[5])]]]
                    for r in rows
                    if detector.names[int(r[5])] in MAP
                ]
            )
    results = {
        name: {cat: score(truth, frames, cat) for cat in MAP.values()}
        for name, frames in pairs.items()
    }
    if results["torch"] != results["onnx"]:
        raise ValueError(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("weights", "data", "references"):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
