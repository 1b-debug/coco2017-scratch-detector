"""Per-category threshold diagnostics. COCOeval remains authoritative for AP."""

import numpy as np


def overlap(box, truth):
    x, y, w, h = box
    a, b, c, d = truth[1:5]
    intersection = max(0, min(x + w, a + c) - max(x, a)) * max(
        0, min(y + h, b + d) - max(y, b)
    )
    area = w * h if len(truth) > 6 and truth[6] else w * h + c * d - intersection
    return intersection / area if area > 0 else 0


def counts(row, category, threshold=0.25):
    gt = [r for r in row["gt"] if r[0] == category]
    crowd = [r for r in gt if len(r) > 6 and r[6]]
    valid = [r for r in gt if not (len(r) > 6 and r[6])]
    missed = set(range(len(valid)))
    false = 0
    for cat, score, *box in sorted(row["pred"], key=lambda r: -r[1]):
        if cat != category or score < threshold:
            continue
        iou, idx = max(((overlap(box, valid[i]), i) for i in missed), default=(0, -1))
        if iou >= 0.5:
            missed.remove(idx)
        elif not any(overlap(box, g) >= 0.5 for g in crowd):
            false += 1
    return np.array([len(valid) - len(missed), false, len(missed)], dtype=int)


def rates(c):
    tp, fp, fn = map(int, c)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
    )


def diagnostics(rows):
    return {
        cat: rates(np.sum([counts(r, cat) for r in rows], axis=0)) for cat in (1, 62)
    }


def timings(rows):
    result = {}
    for key in ("pre", "infer", "post", "total"):
        x = [r["ms"][key] for r in rows]
        result[key] = np.percentile(x, [50, 95, 99]).tolist()
    result["fps"] = float(1000 / np.mean([r["ms"]["total"] for r in rows]))
    return result
