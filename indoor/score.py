"""COCO bounding box AP using the official evaluator and two category IDs."""

import contextlib
import io

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def score(rows):
    truth = COCO()
    anns, predictions, images = [], [], []
    for i, row in enumerate(rows, 1):
        images.append({"id": i})
        for cat, x, y, w, h, *extra in row["gt"]:
            area, crowd = extra if extra else (w * h, 0)
            anns.append(
                dict(
                    id=len(anns) + 1,
                    category_id=cat,
                    image_id=i,
                    bbox=[x, y, w, h],
                    area=area,
                    iscrowd=crowd,
                )
            )
        for cat, conf, *box in row["pred"]:
            predictions.append(dict(category_id=cat, image_id=i, score=conf, bbox=box))
    truth.dataset = dict(
        info={}, images=images, annotations=anns, categories=[{"id": 1}, {"id": 62}]
    )
    with contextlib.redirect_stdout(io.StringIO()):
        truth.createIndex()
        if predictions:
            dt = truth.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = dict(truth.dataset, annotations=[])
            dt.createIndex()
        ev = COCOeval(truth, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, :, 2]

    def mean(x):
        good = x[x >= 0]
        return float(good.mean() * 100) if good.size else None

    return dict(
        ap=mean(p[:, :, :, 0]),
        ap50=mean(p[0, :, :, 0]),
        small=mean(p[:, :, :, 1]),
        person=mean(p[:, :, 0, 0]),
        chair=mean(p[:, :, 1, 0]),
    )
