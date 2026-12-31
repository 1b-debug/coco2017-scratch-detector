"""Reconstruct AP from score ranks and match masks. No source images or coordinates."""
import numpy as np


def unpack(record):
    result = []
    for entry in record:
        labels = np.array(entry["gt"], dtype=np.int64)
        # [image index, 10-bit hit mask, 10-bit exclusion mask]
        ranks = np.array(entry["ranks"], dtype=np.int64).reshape(-1, 3)
        flags = 1 << np.arange(10, dtype=np.int64)
        result.append((labels, ranks[:, 0], (ranks[:, 1, None] & flags) != 0,
                       (ranks[:, 2, None] & flags) != 0))
    return result


def curve(part, repeats=None):
    labels, image, hit, ignored = part
    n = labels.sum() if repeats is None else labels @ repeats
    if not n:
        return None
    if repeats is not None:
        idx = np.repeat(np.arange(len(image)), repeats[image])
        hit, ignored = hit[idx], ignored[idx]
    answer = np.zeros(10)
    # Precision can only improve at a true positive, so skip all other ranks.
    recall = np.linspace(0, 1, 101)
    for j in range(10):
        tp = np.flatnonzero(hit[:, j] & ~ignored[:, j])
        if not len(tp):
            continue
        denom = tp + 1 - np.cumsum(ignored[:, j])[tp]
        nums = np.arange(1, len(tp) + 1)
        precision = nums / (denom + np.spacing(1))
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        indexes = np.searchsorted(nums / n, recall, side="left")
        answer[j] = envelope[indexes[indexes < len(tp)]].sum() * 100 / 101
    return answer


def calculate(parts, repeats=None):
    cats = [curve(part, repeats) for part in parts]
    valid = [r for r in cats if r is not None]
    if not valid:
        return None
    return float(np.mean(valid))


def summary(record):
    full = unpack(record["all"])
    values = [curve(x) for x in full]
    return dict(ap=calculate(full), ap50=float(np.mean([a[0] for a in values if a is not None])),
                person=float(values[0].mean()) if values[0] is not None else None,
                chair=float(values[1].mean()) if values[1] is not None else None,
                small=calculate(unpack(record["small"])))


def paired(records, groups, count=2000, seed=62003):
    units, mapping = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(units), (count, len(units)))
    repeats = np.array([np.bincount(d, minlength=len(units))[mapping] for d in draws])
    ap = {}
    missing = None
    for key, row in records.items():
        parts = unpack(row["all"])
        zero = np.stack([repeats @ part[0] == 0 for part in parts])
        if missing is None:
            missing = zero
        else:
            assert np.array_equal(missing, zero)
        ap[key] = np.array([calculate(parts, r) for r in repeats], dtype=float)
    deltas = {"tiny-minus-nano": ap["tiny-0"] - ap["nano-0"]}
    for model in ["nano", "tiny"]:
        deltas[model + "-transfer"] = np.mean(
            [ap[f"{model}-{seed}"] for seed in (1701, 2903, 4307)], axis=0) - ap[model+"-0"]
    print("draws missing person and chair respectively", missing.sum(axis=1).tolist(), flush=True)
    return {k: dict(interval=np.nanpercentile(v, [2.5, 97.5]).tolist(), missing_class_draws=missing.sum(axis=1).tolist(),
                    defined=int(np.isfinite(v).sum()), draws=count) for k,v in deltas.items()}
