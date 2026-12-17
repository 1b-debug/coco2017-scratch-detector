"""CPU inference shared by paired COCO evaluation and the cross-domain adapter."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from detector import CONFIDENCE, MAX_DETECTIONS, NMS_IOU, decode, letterbox
from prepare_training import CLASS_NAMES


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def tiny_boxes(outputs: list[np.ndarray], size: int) -> np.ndarray:
    rows = []
    for raw in outputs:
        if (
            raw.shape[0:2] != (1, 11)
            or raw.shape[2] != raw.shape[3]
            or size % raw.shape[2]
        ):
            raise ValueError("unexpected TinyDet tensor")
        stride = size // raw.shape[2]
        data = raw[0].transpose(1, 2, 0)
        cls = data[:, :, 5:].argmax(2)
        scores = sigmoid(data[:, :, 4]) * sigmoid(data[:, :, 5:].max(2))
        y, x = np.nonzero(scores >= CONFIDENCE)
        values = data[y, x]
        center = (
            sigmoid(values[:, :2]) * 2
            - 0.5
            + np.stack([x, y], axis=1).astype(np.float32)
        ) * stride
        radius = np.exp(np.clip(values[:, 2:4], -7, 5)) * (2 * stride)
        xyxy = np.clip(np.column_stack([center - radius, center + radius]), 0, size)
        rows.append(np.column_stack([xyxy, scores[y, x], cls[y, x]]))
    pred = np.concatenate(rows)
    pred = pred[(pred[:, 2] > pred[:, 0]) & (pred[:, 3] > pred[:, 1])]
    if not len(pred):
        return pred
    wh = pred[:, :4].copy()
    wh[:, 2:] -= wh[:, :2]
    ids = cv2.dnn.NMSBoxesBatched(
        wh.tolist(),
        pred[:, 4].tolist(),
        pred[:, 5].astype(int).tolist(),
        CONFIDENCE,
        NMS_IOU,
    )
    return pred[np.asarray(ids, dtype=int).reshape(-1)[:MAX_DETECTIONS]]


class PairedDetector:
    def __init__(self, weights: Path, size: int = 384, threads: int = 4):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(weights), options, providers=["CPUExecutionProvider"]
        )
        self.names = dict(enumerate(CLASS_NAMES))
        self.size = size
        self.input = self.session.get_inputs()[0]
        if self.input.shape[2:] != [size, size]:
            raise ValueError(f"input size must match exported ONNX {self.input.shape}")

    def predict(self, image: np.ndarray) -> list:
        tensor, scale, left, top = letterbox(image, self.size)
        raw = self.session.run(None, {self.input.name: tensor})
        if len(raw) == 1:
            return decode(raw[0], image.shape, scale, left, top)
        pred = tiny_boxes(raw, self.size)
        pred[:, [0, 2]] = np.clip((pred[:, [0, 2]] - left) / scale, 0, image.shape[1])
        pred[:, [1, 3]] = np.clip((pred[:, [1, 3]] - top) / scale, 0, image.shape[0])
        return pred.tolist()
