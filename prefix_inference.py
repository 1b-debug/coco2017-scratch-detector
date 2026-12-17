"""Opt-in TinyDet decoder. Keep paired_inference unchanged as a reference."""

import cv2
import numpy as np

from detector import CONFIDENCE, MAX_DETECTIONS, NMS_IOU, decode, letterbox
from paired_inference import PairedDetector as ReferenceDetector
from paired_inference import sigmoid


def prefix_indices(boxes, scores, labels):
    """Expand the ranked prefix until no unseen candidate can enter the output."""
    k = 512
    while True:
        # Always pass the complete list so class offsets and ties stay identical.
        full = k >= len(boxes)
        ids = cv2.dnn.NMSBoxesBatched(
            boxes, scores, labels, CONFIDENCE, NMS_IOU, top_k=0 if full else k
        )
        if full or len(ids) >= MAX_DETECTIONS:
            return np.asarray(ids, dtype=int).reshape(-1)[:MAX_DETECTIONS]
        k *= 2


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
    return pred[
        prefix_indices(
            wh.tolist(), pred[:, 4].tolist(), pred[:, 5].astype(int).tolist()
        )
    ]


class PairedDetector(ReferenceDetector):
    def predict(self, image: np.ndarray) -> list:
        tensor, scale, left, top = letterbox(image, self.size)
        raw = self.session.run(None, {self.input.name: tensor})
        if len(raw) == 1:
            return decode(raw[0], image.shape, scale, left, top)
        pred = tiny_boxes(raw, self.size)
        pred[:, [0, 2]] = np.clip((pred[:, [0, 2]] - left) / scale, 0, image.shape[1])
        pred[:, [1, 3]] = np.clip((pred[:, [1, 3]] - top) / scale, 0, image.shape[0])
        return pred.tolist()
