"""Offline internal AP with per-sequence matching and explicit empty classes."""

from collections import defaultdict
from pathlib import Path

import numpy as np

MAP = {"car": "Car", "person": "Pedestrian"}
IGNORE = {"Car": {"Van"}, "Pedestrian": {"Person_sitting", "Cyclist"}}


def labels(path: Path, frames: int) -> list:
    rows = [[] for _ in range(frames)]
    for line in path.read_text().splitlines():
        parts = line.split()
        f = int(parts[0])
        if f < 0:
            raise ValueError("negative frame")
        if f >= frames:
            continue
        name = parts[2]
        trunc, occ = map(float, parts[3:5])
        box = list(map(float, parts[6:10]))
        if (
            not np.isfinite([trunc, occ, *box]).all()
            or box[2] <= box[0]
            or box[3] <= box[1]
        ):
            raise ValueError("invalid annotation")
        rows[f].append(
            (name, trunc == 0 and 0 <= occ <= 2 and box[3] - box[1] > 25, box)
        )
    return rows


def overlap(a, b):
    """All prediction × label pairs in the current frame."""
    inter = np.maximum(
        0,
        np.minimum(a[:, None, 2:], b[None, :, 2:])
        - np.maximum(a[:, None, :2], b[None, :, :2]),
    ).prod(2)
    pred = (a[:, 2:] - a[:, :2]).prod(1)[:, None]
    truth = (b[:, 2:] - b[:, :2]).prod(1)[None, :]
    return inter / (pred + truth - inter), inter / pred


def score(gt: list, pred: list, category: str) -> dict:
    eligible = 0
    invalid = 0
    entries = {50: [], 75: []}
    ignored = {50: 0, 75: 0}
    for targets, outputs in zip(gt, pred, strict=True):
        pos = [b for n, ok, b in targets if n == category and ok]
        neutral = [
            b
            for n, ok, b in targets
            if (n == category and not ok) or n in IGNORE[category]
        ]
        dc = [b for n, _, b in targets if n == "DontCare"]
        eligible += len(pos)
        rows = np.asarray(
            [r[:5] for r in outputs if r[5] == category], dtype=float
        ).reshape(-1, 5)
        if not np.isfinite(rows).all() or np.any((rows[:, 4] < 0) | (rows[:, 4] > 1)):
            raise ValueError("invalid prediction")
        valid = (rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])
        invalid += int((~valid).sum())
        rows = rows[valid]
        rows = rows[np.argsort(-rows[:, 4], kind="stable")]
        iou, ioa = overlap(rows[:, :4], np.asarray(pos + neutral + dc).reshape(-1, 4))
        boundary = len(pos) + len(neutral)
        skip = (
            (rows[:, 3] - rows[:, 1] <= 25)
            | (iou[:, len(pos) : boundary] >= 0.5).any(1)
            | (ioa[:, boundary:] > 0.5).any(1)
        )
        for threshold, items in entries.items():
            hits = iou[:, : len(pos)] >= threshold / 100
            outcome = np.zeros(len(rows), dtype=bool)
            for i in np.flatnonzero(hits.any(1)):
                if hits[i].any():
                    j = np.argmax(np.where(hits[i], iou[i, : len(pos)], -1))
                    hits[:, j] = False
                    outcome[i] = True
            keep = outcome | ~skip
            ignored[threshold] += int((~keep).sum())
            items.extend(zip(rows[keep, 4], outcome[keep], strict=True))
    report = {"gt": eligible, "invalid": invalid}
    for threshold, items in entries.items():
        items.sort(key=lambda r: -r[0])
        tp = np.cumsum([item[1] for item in items], dtype=int)
        matched = int(tp[-1]) if len(tp) else 0
        ap = None
        if eligible:
            envelope = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[
                ::-1
            ]
            required = (np.arange(101) * eligible + 99) // 100
            ap = float(np.r_[envelope, 0][np.searchsorted(tp, required)].mean() * 100)
        report[str(threshold)] = {
            "ap": ap,
            "tp": matched,
            "fp": len(tp) - matched,
            "fn": eligible - matched,
            "ignored": ignored[threshold],
        }
    return report


def summarize(results: list, seeds: list) -> dict:
    summary = {}
    for cat in MAP.values():
        for threshold in ("50", "75"):
            grouped = defaultdict(dict)
            groups = {}
            for r in results:
                grouped[r["model"]][r["seq"]] = r["scores"][cat][threshold]["ap"]
                groups[r["seq"]] = r["group"]
            if any(set(v) != set(groups) for v in grouped.values()):
                raise ValueError("unpaired sequence")
            seq = sorted(groups)
            valid = [s for s in seq if grouped["official"][s] is not None]
            if any(
                set(valid) != {s for s, x in v.items() if x is not None}
                for v in grouped.values()
            ):
                raise ValueError("inconsistent eligibility")
            macro = {
                name: float(np.mean([v[s] for s in valid])) if valid else None
                for name, v in grouped.items()
            }
            stats = {
                "macro": macro,
                "eligible": valid,
                "empty": sorted(set(seq) - set(valid)),
            }
            summary[cat + threshold] = stats
            if not valid:
                stats["discarded"] = 10000
                continue
            delta = np.asarray(
                [
                    [
                        grouped[f"tiny-{seed}"][s] - grouped[f"yolo-{seed}"][s]
                        for s in valid
                    ]
                    for seed in seeds
                ]
            )
            unique = sorted(set(groups.values()))
            draws = np.random.default_rng(31415).choice(unique, (10000, len(unique)))
            copies = (draws[:, :, None] == np.array([groups[s] for s in valid])).sum(1)
            nonempty = copies.sum(1) > 0
            dist = (copies[nonempty] @ delta.mean(0)) / copies[nonempty].sum(1)
            stats.update(
                deltas=delta.mean(1).tolist(),
                mean=float(delta.mean()),
                discarded=int((~nonempty).sum()),
                interval=np.percentile(dist, [2.5, 97.5]).tolist()
                if len(dist)
                else None,
            )
    return summary
