"""Core-method check only, 80 categories on the BY-2.0 slice of COCO val2017."""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .engine import GRID, STRIDE, prepare, SIZE
from .models import detector
from .pilot import configure


@torch.no_grad()
def run(root, base, out):
    configure()
    out.mkdir()
    truth = COCO(str(base / "annotations" / "instances_val2017.json"))
    ids = sorted(i for i, im in truth.imgs.items() if im["license"] == 4)
    cats = sorted(truth.getCatIds())
    if len(ids) != 857 or len(cats) != 80:
        raise ValueError("incorrect COCO snapshot")
    for name in ("nano", "tiny"):
        net = detector(root, name).cuda()
        from yolox.utils import postprocess

        det = []
        err = []
        for j, i in enumerate(ids):
            im = cv2.imread(str(base / "val2017" / f"{i:012d}.jpg"))
            ratio = SIZE / max(im.shape[:2])
            raw = net(torch.from_numpy(prepare(im)).cuda())
            decoded = net.head.decode_outputs(raw.clone(), dtype=raw.type())
            if not torch.isfinite(decoded).all():
                raise FloatingPointError(i)
            if j < 10:
                p = raw[0].cpu().numpy()
                expected = np.column_stack(
                    ((p[:, :2] + GRID) * STRIDE, np.exp(p[:, 2:4]) * STRIDE, p[:, 4:])
                )
                diff = np.abs(decoded[0].cpu().numpy() - expected)
                err.append([float(diff[:, :4].max()), float(diff[:, 4:].max())])
                if err[-1][0] > 0.01 or err[-1][1] > 1e-4:
                    raise ValueError((i, err))
            output = postprocess(decoded, 80, 0.001, 0.65)[0]
            if output is not None:
                boxes = output.cpu()
                boxes[:, :4] /= ratio
                boxes[:, 2:4] -= boxes[:, :2]
                for row in boxes:
                    det.append(
                        dict(
                            image_id=i,
                            category_id=cats[int(row[6])],
                            score=float(row[4] * row[5]),
                            bbox=row[:4].tolist(),
                        )
                    )
        (out / f"{name}-detections.json").write_text(json.dumps(det, allow_nan=False))
        ev = COCOeval(truth, truth.loadRes(det), "bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        print(name, len(det), err, flush=True)
        (out / f"{name}.json").write_text(
            json.dumps(dict(ids=ids, errors=err, stats=ev.stats.tolist()))
        )
        del ev, net


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
