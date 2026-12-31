"""Offline replay for the anonymized numerical receipts, without model loading."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from .ranks import summary, paired
from .checks import groups_and_cases, selection, compare, resources


def load(folder, name):
    return json.loads(gzip.decompress((folder / name).read_bytes()))


def equal(a, b):
    if isinstance(a, dict):
        if set(a) != set(b):
            raise ValueError("different fields")
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, str):
        if a != b:
            raise ValueError("different labels")
    elif a is None:
        if b is not None:
            raise ValueError("missing target")
    elif np.shape(a) != np.shape(b) or not np.allclose(a, b, atol=1e-7, rtol=1e-10):
        raise ValueError((a, b))


def verify(folder, bootstrap=False):
    models = ("nano", "tiny")
    modes = ("torch-cpu", "torch-cuda", "ort-cpu", "ort-cuda", "trt")
    raw_keys = {f"{m}-{s}" for m in models for s in (0, 1701, 2903, 4307)}
    deploy_keys = {f"{m}-{mode}-{b}" for m in models for mode in modes for b in (16,32)}
    result = {}
    def read(key):
        return json.loads((folder / (key + ".json")).read_bytes())
    fit = raw_keys - {"nano-0", "tiny-0"}
    selection(read("training"), fit)
    expected = ({"train-"+k for k in fit} | {"ap-"+k for k in raw_keys} |
                {"speed-"+k for k in deploy_keys} | {"mem-"+k for k in deploy_keys if "cpu" not in k})
    resources(load(folder, "telemetry.json.gz"), read("resources"), expected, equal)
    frames = load(folder, "paired-errors.json.gz")
    if set(frames) != deploy_keys:
        raise ValueError("deployment coverage")
    equal({k: compare(v, int(k[-2:])) for k, v in frames.items()}, read("differences"))
    cases = []
    for split, n in [("indoor",331), ("general",857), ("speed",100)]:
        table = json.loads((folder/(split+".json")).read_bytes())
        target = deploy_keys if split == "speed" else raw_keys
        if set(table) != target:
            raise ValueError("incomplete table")
        groups, truth = None, None
        local = {}
        for key in sorted(target):
            row = load(folder, f"{split}-{key}.json.gz")
            local[key] = row
            gt = [k["gt"] for k in row["all"]]
            if groups is None:
                groups, truth = row["groups"], gt
            if groups != row["groups"] or truth != gt or len(groups) != n:
                raise ValueError("pairing")
            for part in row["all"] + row["small"]:
                if len(part["gt"]) != n or any(x < 0 for x in part["gt"]):
                    raise ValueError("invalid denominators")
                if any(not (0 <= i < n and 0 <= h < 1024 and 0 <= g < 1024)
                       for i,h,g in part["ranks"]):
                    raise ValueError("invalid rank")
            equal(summary(row), table[key]["ap"])
            if split == "indoor":
                group, examples = groups_and_cases(row, table[key], key.split("-")[0])
                equal(group, table[key]["by_group"])
                if key.endswith("-0"):
                    cases.extend(examples)
            y = np.asarray(row["counts"])
            if y.shape != (n,2,3) or np.min(y) < 0 or not np.array_equal(y[:,:,0]+y[:,:,2],np.array(gt).T):
                raise ValueError("inconsistent class totals")
            for c, (tp,fp,fn) in zip(("1","62"), y.sum(axis=0)):
                equal(dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                           recall=tp/(tp+fn) if tp+fn else None),table[key]["rates"][c])
            if split == "speed":
                ms = np.array([[r[k] for k in ("pre","infer","post","total")] for r in row["ms"]])
                if ms.shape != (n,4) or not np.isfinite(ms).all() or np.min(ms)<=0:
                    raise ValueError("invalid time")
                equal(ms[:,:3].sum(axis=1), ms[:,3])
                actual = dict(zip(("pre","infer","post","total"),np.percentile(ms,[50,95,99],axis=0).T))
                actual["fps"] = 1000/ms[:,3].mean()
                equal(actual, table[key]["latency"])
        print(split, len(target), n*len(target), "OK", flush=True)
        if split=="indoor":
            if cases != read("cases"):
                raise ValueError("failure examples")
            if len(set(groups))!=14:
                raise ValueError("expected 14 realized units")
            if bootstrap:
                equal(paired(local,groups),json.loads((folder/"intervals.json").read_bytes()))
                print("paired bootstrap OK", flush=True)
        result[split] = table
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bootstrap", action="store_true")
    options = parser.parse_args()
    verify(options.folder, options.bootstrap)
