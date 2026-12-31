"""Check selection, group denominators, failure examples and measured resource peaks."""
import numpy as np
from .ranks import unpack, curve, calculate


def groups_and_cases(row, table, model):
    labels = np.asarray(row["groups"])
    counts = np.asarray(row["counts"])
    result, cases = {}, []
    full, small = (unpack(row[k]) for k in ("all", "small"))
    for unit in range(14):
        select = labels == unit
        if not select.any():
            raise ValueError("group missing")
        weights = select.astype(int)
        curves = [curve(x, weights) for x in full]
        present = [v[0] for v in curves if v is not None]
        ap = dict(ap=calculate(full, weights), ap50=np.mean(present) if present else None,
                  small=calculate(small, weights))
        for key, v in zip(("person", "chair"), curves):
            ap[key] = None if v is None else v.mean()
        rates = {}
        for cat, (tp, fp, fn) in zip(("1", "62"), counts[select].sum(axis=0)):
            rates[cat] = dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else None,
                              recall=tp/(tp+fn) if tp+fn else None)
        result[str(unit)] = dict(n=select.sum(), ap=ap, rates=rates)
    for j, cat in enumerate((1, 62)):
        for k, reason in ((2, "miss"), (1, "false positive")):
            i = int(counts[:, j, k].argmax())
            cases.append(dict(model=model, index=i, category=cat, reason=reason,
                              counts=counts[i, j].tolist()))
    return result, cases


def selection(records, expected):
    if set(records) != expected:
        raise ValueError("selection coverage")
    for name, item in records.items():
        model, seed = name.split("-")
        if item["config"] != dict(name=model, seed=int(seed), epochs=6, patience=2):
            raise ValueError("training configuration")
        best, chosen, stale = -1, 0, 0
        for epoch, h in enumerate(item["history"], 1):
            steps = np.asarray(h["steps"])
            if (h["epoch"] != epoch or epoch > 6 or stale >= 2 or h["n"] != 67
                    or steps.shape != (17, 2) or not np.isfinite(steps).all()):
                raise ValueError("training steps or patience")
            score = h["dev"]["ap"]
            if not 0 <= score <= 100:
                raise ValueError("dev AP")
            if score > best:
                best, chosen, stale = score, epoch, 0
            else:
                stale += 1
        if (best, chosen, stale, item["stopped"]) != (item["best"], item["chosen"], 2, "patience") or item["stale"] != stale:
            raise ValueError("checkpoint selection")


def compare(frames, bits):
    if len(frames) != 100 or any(n != m + len(p) for n, m, e, p in frames):
        raise ValueError("paired frame count")
    ref, miss, extra = np.sum([r[:3] for r in frames], axis=0)
    pairs = np.array([p for r in frames for p in r[3]])
    if not np.isfinite(pairs).all() or pairs[:, 0].min() < .5:
        raise ValueError("box matching")
    _, edge, conf = pairs.max(axis=0)
    sensitive = (miss+extra > 0 or edge > .5 or conf > .001) if bits == 32 else (
        miss+extra > .05*ref or edge > 4 or conf > .04)
    return dict(ref=ref, missed=miss, extra=extra, minimum_iou=pairs[:, 0].min(),
                edge_px=edge, confidence=conf, sensitive=bool(sensitive),
                mismatch=[[i, r[1], r[2]] for i, r in enumerate(frames) if r[1]+r[2]])


def resources(series, report, expected, equal):
    if set(series) != expected or set(report) != expected:
        raise ValueError("resource coverage")
    for key, row in series.items():
        times, temp, free, ram = np.asarray(row["readings"]).T
        actual = dict(ram_mib=row["peak_bytes"]/2**20, cpu_s=row["cpu_s"], temp_C=max(temp),
                      min_ram_gib=min(ram), gpu_free_mib=min(free), gpu_delta_mib=free[0]-min(free),
                      samples=len(times), max_interval=max(np.diff(times), default=0))
        if key.startswith("mem-"):
            ns, size = np.asarray(row["memory"]).T
            gaps = np.diff(ns)/1e6
            if len(ns) != 100 or min(gaps) <= 0:
                raise ValueError("GPU sampling")
            speed = report["speed-"+key[4:]]
            if speed["memory_run"] != key:
                raise ValueError("memory mapping")
            equal([len(ns), max(size)/2**20, min(gaps), np.median(gaps), max(gaps)],
                  [speed["memory_samples"], speed["process_mib"], *speed["memory_intervals_ms"]])
        equal(actual, {k: report[key][k] for k in actual})
