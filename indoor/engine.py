"""Shared pixel and score conventions for indoor and COCO runs."""

import cv2
import numpy as np
import torch
from torchvision.ops import nms

SIZE = 416
CATEGORIES = {0: 1, 56: 62}


def prepare(image):
    h, w = image.shape[:2]
    ratio = SIZE / max(h, w)
    out = np.full((SIZE, SIZE, 3), 114, np.uint8)
    tw, th = int(w * ratio), int(h * ratio)
    out[:th, :tw] = cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(out.transpose(2, 0, 1)[None], dtype=np.float32)


def mesh():
    coords, scales = [], []
    for stride in [8, 16, 32]:
        side = SIZE // stride
        coords.append(np.indices((side, side))[::-1].reshape(2, -1).T)
        scales.append(np.full((side * side, 1), stride))
    return np.vstack(coords).astype(np.float32), np.vstack(scales).astype(np.float32)


GRID, STRIDE = mesh()


def decode(raw, shape, threshold=0.001, classes=CATEGORIES):
    p = np.asarray(raw, np.float32)
    if p.shape != (1, len(GRID), 85) or not np.isfinite(p).all():
        raise ValueError("invalid predictions")
    p = p[0]
    center = (p[:, :2] + GRID) * STRIDE
    half = np.exp(p[:, 2:4]) * STRIDE / 2
    xyxy = np.column_stack((center - half, center + half))
    h, w = shape[:2]
    boxes = np.clip(xyxy * (max(h, w) / SIZE), 0, np.array([w, h, w, h], np.float32))
    valid = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
    result = []
    for idx, cat in classes.items():
        scores = p[:, 4] * p[:, idx + 5]
        ids = np.flatnonzero(valid & (scores >= threshold))
        if len(ids):
            kept = nms(
                torch.from_numpy(boxes[ids]), torch.from_numpy(scores[ids]), 0.65
            )
            for i in ids[kept.numpy()[:100]]:
                x, y, r, b = boxes[i].tolist()
                result.append([cat, float(scores[i]), x, y, r - x, b - y])
    return sorted(result, key=lambda row: -row[1])[:100]
