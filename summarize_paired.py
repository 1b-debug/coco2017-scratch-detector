"""Verify paired-v1 receipts and aggregate COCOeval outputs. No model execution."""

import argparse
import hashlib
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FREEZE = "5bbc821112aa5e327ee0ce70c7f0aaec641304f7"
CLASSES = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def history(paths):
    rows = []
    for path in sorted(paths):
        with path.open() as stream:
            meta = json.loads(next(stream))
            start = meta["start"]
            require(
                0 <= start <= len(rows)
                and (start == 0 or meta["parent"]["step"] == start),
                "attempt chain",
            )
            rows = rows[:start]
            for line in stream:
                row = json.loads(line)
                require(row["step"] == len(rows) + 1, "step gap")
                require(
                    np.isfinite(
                        [row[k] for k in ("loss", "lr", "seconds", "grad")]
                    ).all(),
                    "nonfinite",
                )
                rows.append(row)
    return rows


def training(path, spec, variant, n, seed, pool_hash, files):
    meta = read(path / "manifest.json")
    result = read(path / "result.json")
    last = read(path / "last.json")
    recipe = {
        k: v
        for k, v in meta.items()
        if k not in ("key", "run_id", "started", "dirty", "commit")
    }
    require(
        fingerprint(recipe) == meta["key"] and meta["run_id"] == path.name, "recipe"
    )
    require(
        meta["commit"] == FREEZE and meta["dirty"] in ([], ["?? Ultralytics/"]),
        "source tree",
    )
    require(
        meta["manifest"] == pool_hash and meta["files"] == files,
        "training source or pool",
    )
    require(
        (variant, n, seed, spec)
        == (meta["variant"], meta["count"], meta["seed"], meta["config"]),
        "arm",
    )
    steps, batch = spec["steps"], spec["batch"]
    require(
        result["steps"] == last["step"] == steps
        and result["draws"] == steps * batch
        and result["unique"] == n,
        "budget",
    )
    require(
        result["final"] != meta["initial"]
        and sha(path / "final.onnx") == result["onnx"],
        "endpoint",
    )
    require(
        last["path"] == f"step-{steps:06}.pt"
        and sha(path / last["path"]) == last["sha"],
        "checkpoint",
    )
    rng = np.random.default_rng(seed)
    draws = np.load(path / "draws.npy")
    expected = np.concatenate(
        [rng.permutation(n) for _ in range(steps * batch // n)]
    ).reshape(steps, batch)
    require(
        np.array_equal(draws, expected)
        and hashlib.sha256(draws.tobytes()).hexdigest() == meta["draws"],
        "draws",
    )
    attempts = sorted(path.glob("attempt-*.jsonl"))
    rows = history(attempts)
    require(
        len(rows) == steps and max(r["peak"] for r in rows) == result["peak"],
        "attempt endpoint",
    )
    aug = []
    batches = {}
    for i, r in enumerate(rows, 1):
        require(r["sample"] == draws[i - 1, 0], "sample")
        aug.append(int(np.random.SeedSequence([seed, i, 117]).generate_state(1)[0]))
        require(r["augmentation_seed"] == aug[-1], "augmentation")
        if i % spec["save"] in (0, 1):
            batches[i] = r["batch_sha"]
    return {
        **result,
        **{
            k: meta[k]
            for k in (
                "dirty",
                "initial",
                "params",
                "device",
                "key",
                "started",
                "python",
                "pytorch",
            )
        },
        "draws": meta["draws"],
        "exposures": result["draws"],
        "attempts": {p.name: sha(p) for p in attempts},
        "checkpoint": last["sha"],
        "wall_s": (
            datetime.fromisoformat(result["ended"])
            - datetime.fromisoformat(meta["started"])
        ).total_seconds(),
        "batch_times_ms": np.percentile(
            [1000 * r["seconds"] for r in rows], [50, 95]
        ).tolist(),
        "aug_hash": fingerprint(aug),
        "batch_hash": fingerprint(batches),
        "first_sample": rows[0]["sample"],
        "first_aug": aug[0],
        "first_batch": batches[1],
        "loss_end": rows[-1]["loss"],
    }


def check_streams(train, seeds):
    for seed in seeds:
        arms = [v for k, v in train.items() if k.endswith(f"-12000-s{seed}")]
        for key in ("aug_hash", "batch_hash", "draws", "first_sample", "first_batch"):
            require(len({arm[key] for arm in arms}) == 1, key)
        for key in ("aug_hash", "initial"):
            require(
                train[f"tiny-2400-s{seed}"][key] == train[f"tiny-12000-s{seed}"][key],
                key,
            )
    for name in {k.rsplit("-", 1)[0] for k in train}:
        for key in (
            "initial",
            "aug_hash",
            "batch_hash",
            "draws",
            "first_aug",
            "first_sample",
            "first_batch",
        ):
            require(
                len({train[f"{name}-s{s}"][key] for s in seeds}) == len(seeds),
                f"{name} {key}",
            )


def verified_eval(folder, model, split, ids, labels, official):
    result = read(folder / "result.json")
    require(
        result["weights"] == sha(model) and result["bytes"] == model.stat().st_size,
        "weights",
    )
    require(result["predictions"] == sha(folder / "predictions.json"), "predictions")
    require(
        result["split"] == split
        and result["ids"] == fingerprint(ids)
        and result["images"] == len(ids)
        and result["labels"] == labels,
        "partition",
    )
    require(
        result["official"] == official
        and result["threads"] == 4
        and result["size"] == 384
        and result["warmup"] == 12,
        "settings",
    )
    t = np.load(folder / "timing.npy")
    require(
        t.shape == (len(ids), 2) and np.isfinite(t).all() and (t > 0).all(), "timing"
    )
    for col, key in enumerate(("io_ms", "latency_ms")):
        np.testing.assert_allclose(
            np.percentile(t[:, col], [50, 95]), result[key], rtol=1e-10
        )
    np.testing.assert_allclose(1000 / t[:, 1].mean(), result["fps"], rtol=1e-10)
    require(set(result["scores"]["AP_by_class"]) == set(CLASSES.values()), "categories")
    return {
        **result,
        "receipt": sha(folder / "result.json"),
        "timing": sha(folder / "timing.npy"),
    }


def metrics(report):
    scores = report["scores"]
    ap = {k: v for k, v in scores.items() if k != "AP_by_class"}
    ap.update(scores["AP_by_class"])
    return {
        **{k: v * 100 for k, v in ap.items()},
        "P50_ms": report["latency_ms"][0],
        "P95_ms": report["latency_ms"][1],
        "fps": report["fps"],
        "cold_s": report["cold_s"],
        "bytes": report["bytes"],
    }


def stats(rows):
    keys = list(rows[0])
    raw = np.array([[r[k] for k in keys] for r in rows], float)
    ids = np.random.default_rng(31415).integers(len(rows), size=(10000, len(rows)))
    lo, hi = np.percentile(raw[ids].mean(axis=1), [2.5, 97.5], axis=0)
    return {
        k: {
            "mean": raw[:, i].mean(),
            "ci95": [lo[i], hi[i]],
            "values": raw[:, i].tolist(),
        }
        for i, k in enumerate(keys)
    }


def primary(delta):
    return (
        min(delta["AP_small"]["values"]) > 0
        and delta["AP_small"]["mean"] >= 0.5
        and delta["AP"]["mean"] >= -0.5
    )


def aggregate(evals, names, seeds):
    groups = {}
    pairs = {}
    for name in names:
        keys = [f"{name}-s{s}" for s in seeds]
        if all(k in evals for k in keys):
            groups[name] = [metrics(evals[k]) for k in keys]
    for a, b in combinations(groups, 2):
        rows = []
        for ref, new in zip(groups[a], groups[b]):
            rows.append(
                {
                    **{k: new[k] - ref[k] for k in ref},
                    "P50_change_pct": 100 * (new["P50_ms"] / ref["P50_ms"] - 1),
                }
            )
        pairs[f"{b} minus {a}"] = stats(rows)
    main = pairs.get("small-12000 minus tiny-12000")
    return {
        "means": {k: stats(v) for k, v in groups.items()},
        "paired": pairs,
        "primary_pass": primary(main) if main else None,
    }


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    area = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return area / (w * h + s * t - area) if area else 0


def matched(predictions, truth):
    found = {}
    for pred in sorted(predictions, key=lambda r: -r["score"]):
        if pred["score"] < 0.1:
            break
        key = pred["image_id"], pred["category_id"]
        candidates = [
            (iou(pred["bbox"], gt["bbox"]), -gt["id"])
            for gt in truth.get(key, [])
            if gt["id"] not in found
        ]
        best, neg = max(candidates, default=(0, 0))
        if best >= 0.5:
            found[-neg] = {"prediction": pred, "iou": best}
    return found


def cases(folder, truth, seed):
    a, b = [
        matched(
            read(folder / f"coco-v1-{v}-12000-s{seed}-development/predictions.json"),
            truth,
        )
        for v in ("tiny", "small")
    ]
    small = {
        r["id"]: r for rows in truth.values() for r in rows if 0 < r["area"] <= 1024
    }
    result = {}
    for direction, hit, miss in [("recovered", b, a), ("lost", a, b)]:
        ids = sorted(
            (hit.keys() - miss.keys()) & small.keys(),
            key=lambda i: (small[i]["image_id"], i),
        )
        result[direction] = {"count": len(ids), "first": None}
        if ids:
            i = ids[0]
            result[direction]["first"] = {
                **hit[i],
                "truth": {
                    k: small[i][k]
                    for k in ("id", "category_id", "image_id", "area", "bbox")
                },
            }
    return result


def collect(args):
    spec = read(args.frozen / "experiments/paired-v1.json")
    pool = read(args.pool / "manifest.json")
    pool_hash = sha(args.pool / "manifest.json")
    require(pool["rgb_sha"] == sha(args.pool / "rgb.npy"), "RGB cache")
    scale = read(args.data / "scale/manifest.json")
    splits = {
        "development": sorted(scale["development"]["image_ids"]),
        "evaluation": sorted(scale["evaluation_image_ids"]),
    }
    ids = splits["development"] + splits["evaluation"]
    labels = args.data / "annotations/instances_val2017.json"
    label_hash = sha(labels)
    gt = read(labels)
    require(
        len(splits["development"]) == 500
        and len(ids) == len(set(ids)) == 5000
        and sorted(ids) == sorted(r["id"] for r in gt["images"]),
        "partition ids",
    )
    train_ids = {r["id"] for r in pool["records"]}
    require(
        len(train_ids) == len(pool["records"]) == 12000
        and pool["small"] == 2400
        and not train_ids.intersection(ids),
        "training ids",
    )
    truth = {}
    dev = set(splits["development"])
    for r in gt["annotations"]:
        if r["image_id"] in dev and r["category_id"] in CLASSES and not r["iscrowd"]:
            truth.setdefault((r["image_id"], r["category_id"]), []).append(r)
    del gt
    files = {
        p.name: sha(p)
        for p in [
            args.frozen / n
            for n in ("train_paired.py", "training_pool.py", "train_scale.py")
        ]
        + list((args.frozen / "tinydet").glob("*.py"))
    }
    train = {}
    models = {"official": args.official}
    names = [f"{v}-{n}" for v, n in spec["arms"]]
    for seed in spec["seeds"]:
        for variant, n in spec["arms"]:
            name = f"{variant}-{n}-s{seed}"
            path = args.train / f"coco-v1-{name}"
            train[name] = training(path, spec, variant, n, seed, pool_hash, files)
            models[name] = path / "final.onnx"
    check_streams(train, spec["seeds"])
    report = {
        "freeze": FREEZE,
        "files": files,
        "pool": pool_hash,
        "spec": spec,
        "training": train,
        "missing": [],
        "cases": {},
    }
    for split, image_ids in splits.items():
        results = {}
        for name, model in models.items():
            prefix = "official" if name == "official" else "coco-v1-" + name
            folder = args.evals / f"{prefix}-{split}"
            if not (folder / "result.json").is_file():
                report["missing"].append(folder.name)
                continue
            results[name] = verified_eval(
                folder, model, split, image_ids, label_hash, name == "official"
            )
        report[split] = {
            "receipts": results,
            **aggregate(results, names, spec["seeds"]),
        }
        if split == "development":
            for seed in spec["seeds"]:
                if all(f"{v}-12000-s{seed}" in results for v in ("tiny", "small")):
                    report["cases"][seed] = cases(args.evals, truth, seed)
    return report


def tables(report):
    missing = len(report["missing"])
    yield "# COCO 2017 · six road classes / 六类目标检测"
    yield f"**{38 - missing}/38** completed splits. AP in points. Separate historical validation partitions. 预训练单列。"
    if missing:
        yield "**Incomplete / 未完成** — " + ", ".join(report["missing"])
    yield "## Training / 随机初始化训练"
    yield "|Run|Unique|Exposures|Steps|Parameters|Peak MiB|Wall s|"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for name, r in report["training"].items():
        yield f"|{name}|{r['unique']}|{r['exposures']}|{r['steps']}|{r['params']}|{r['peak'] / 2**20:.1f}|{r['wall_s']:.1f}|"
    for split in ("evaluation", "development"):
        part = report[split]
        yield f"## {split} · 384 px · CPU"
        keys = [
            "AP",
            "AP50",
            "AP75",
            "AP_small",
            "AP_medium",
            "AP_large",
            *CLASSES.values(),
            "P50_ms",
            "P95_ms",
            "fps",
            "cold_s",
            "bytes",
        ]
        yield "|Run|" + "|".join(keys) + "|"
        yield "|---|" + "---:|" * len(keys)
        for name, r in part["receipts"].items():
            label = "Official YOLO11n (COCO pretrained)" if name == "official" else name
            values = metrics(r)
            yield f"|{label}|" + "|".join(f"{values[k]:.3f}" for k in keys) + "|"
        if part["means"]:
            yield "### Mean and paired differences / 三种子均值与配对差"
            yield "Descriptive 95% intervals over three paired seeds. 全部指标的原始值与区间见 JSON。"
            keys = ["AP", "AP_small", "P50_ms"]
            yield "|Group|" + "|".join(keys) + "|"
            yield "|---|" + "---:|" * len(keys)
            for name, r in {**part["means"], **part["paired"]}.items():
                yield (
                    f"|{name}|"
                    + "|".join(
                        f"{r[k]['mean']:.3f} [{r[k]['ci95'][0]:.3f}, {r[k]['ci95'][1]:.3f}]"
                        for k in keys
                    )
                    + "|"
                )
        if split == "evaluation":
            status = {
                None: "pending / 待齐",
                True: "met / 达标",
                False: "failed / 未达标",
            }[part["primary_pass"]]
            yield f"Primary small-object criterion / 主假设判据 **{status}**"
    yield "## Small-object examples / 开发集小目标案例"
    yield "|Seed|Change|Count|First image|Annotation|Score|IoU|"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for seed, rows in report["cases"].items():
        for direction, r in rows.items():
            first = r["first"]
            detail = (
                "—|—|—|—"
                if not first
                else f"{first['truth']['image_id']}|{first['truth']['id']}|{first['prediction']['score']:.4f}|{first['iou']:.4f}"
            )
            yield f"|{seed}|{direction}|{r['count']}|{detail}|"


def markdown(report):
    lines = []
    for line in tables(report):
        if lines and not (line.startswith("|") and lines[-1].startswith("|")):
            lines.append("")
        lines.append(line)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "train", "evals", "data", "pool", "official", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--table", type=Path)
    options = cli.parse_args()
    report = collect(options)
    if report["missing"] and not options.partial:
        raise SystemExit(f"Missing receipts: {report['missing']}")
    options.output.parent.mkdir(exist_ok=True, parents=True)
    with options.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    if options.table:
        with options.table.open("x", encoding="utf8") as stream:
            stream.write(markdown(report))
    print(
        "Verified training",
        len(report["training"]),
        "missing evaluations",
        len(report["missing"]),
    )
