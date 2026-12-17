"""Evaluate frozen detectors without training or accessing tracking results."""

import argparse
import gzip
import hashlib
import json
import shutil
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from detector import Detector
from prefix_inference import PairedDetector

from .score import MAP, labels, score, summarize

SPLIT = "1ff7c70a595eb03e31f8612c189a50460af4fd5f222188813a3f27582e403599"
OFFICIAL = "f02c60f72684d992f82cec62ce394ffb237dd7590f781b4736a7f0e9715cf23e"
SEQUENCES = ["0010", "0011", "0012", "0013", "0018", "0019", "0020"]


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p: Path):
    return json.loads(p.read_bytes())


def save(p: Path, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(p)


def models(runs, official, seeds):
    if sha(official) != OFFICIAL:
        raise ValueError("unexpected official weights")
    yield "official", official
    for s in seeds:
        for arch in ("tiny", "yolo"):
            root = runs / f"coco-v1-{arch}-12000-s{s}"
            config = read(root / "manifest.json")
            result = read(root / "result.json")
            if [
                config["variant"],
                config["seed"],
                config["count"],
                result["steps"],
                result["unique"],
                result["onnx"],
            ] != [arch, s, 12000, 3000, 12000, sha(root / "final.onnx")]:
                raise ValueError("endpoint mismatch")
            yield f"{arch}-{s}", root / "final.onnx"


def infer(model, detector, data, spec, count, path):
    crc = []
    elapsed = []
    seq = spec["sequence"]
    with gzip.open(path, "xt", compresslevel=2) as stream:
        for i in range(count):
            raw = (data / "image_02" / seq / f"{i:06}.png").read_bytes()
            crc.append(zlib.crc32(raw))
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("bad image")
            start = time.perf_counter()
            pred = detector.predict(image)
            elapsed.append(time.perf_counter() - start)
            if not np.isfinite(pred).all():
                raise ValueError("nonfinite detection")
            boxes = [
                r[:5] + [MAP[detector.names[int(r[5])]]]
                for r in pred
                if detector.names[int(r[5])] in MAP
            ]
            print(
                json.dumps(
                    {
                        "frame": i,
                        "image": hashlib.sha256(raw).hexdigest(),
                        "boxes": boxes,
                    },
                    allow_nan=False,
                ),
                file=stream,
            )
    if (
        count == spec["frames"]
        and hashlib.sha256(json.dumps(crc).encode()).hexdigest()
        != spec["ordered_crc_sha256"]["image_2"]
    ):
        raise ValueError("ordered image CRC mismatch")
    return {
        "model": model,
        "seq": seq,
        "group": spec["group"],
        "frames": count,
        "predictions": sha(path),
        "inference_s": sum(elapsed),
    }


def measure(path, record, data, spec):
    if sha(path) != record["predictions"]:
        raise ValueError("prediction hash")
    truth = data / "label_02" / (record["seq"] + ".txt")
    if sha(truth) != spec["sha256"]["label_02"]:
        raise ValueError("label hash")
    gt = labels(truth, record["frames"])
    with gzip.open(path, "rt") as f:
        rows = [json.loads(l) for l in f]
    if [r["frame"] for r in rows] != list(range(len(gt))):
        raise ValueError("missing frame")
    return {c: score(gt, [r["boxes"] for r in rows], c) for c in MAP.values()}


def main(a):
    if sha(a.split) != SPLIT:
        raise ValueError("split digest")
    official = a.mode == "evaluation"
    specs = {
        r["sequence"]: r
        for r in read(a.split)
        if r["split"] == ("evaluation" if official else "development")
    }
    if official and sorted(specs) != SEQUENCES:
        raise ValueError("split")
    if not official:
        specs = {"0000": specs["0000"]}
    seeds = [17, 29, 43] if official else [17]
    endpoints = dict(models(a.runs, a.official, seeds))
    folder = Path(__file__).parent
    sources = [
        *(folder / name for name in ("__init__.py", "__main__.py", "score.py")),
        folder / "protocol.md",
        *(
            folder.parent / name
            for name in (
                "prefix_inference.py",
                "paired_inference.py",
                "detector.py",
                "prepare_training.py",
            )
        ),
    ]
    key = {
        "mode": a.mode,
        "config": SPLIT,
        "weights": {k: sha(p) for k, p in endpoints.items()},
        "source": {p.name: sha(p) for p in sources},
        "versions": [cv2.__version__, np.__version__, ort.__version__],
    }
    a.out.mkdir(exist_ok=True, parents=True)
    manifest = a.out / "manifest.json"
    if manifest.exists():
        if read(manifest)["key"] != key:
            raise ValueError("source changed")
    elif a.replay:
        raise ValueError("no run")
    else:
        save(manifest, {"key": key, "started": datetime.now(UTC).isoformat()})
    results = []
    cv2.setNumThreads(1)
    for model, weights in endpoints.items():
        detector = None
        for seq, spec in specs.items():
            dest = a.out / f"{model}-{seq}"
            receipt = dest / "result.json"
            if receipt.exists():
                r = read(receipt)
                if (
                    r["model"] != model
                    or r["seq"] != seq
                    or r["frames"] != (spec["frames"] if official else 12)
                    or r["group"] != spec["group"]
                ):
                    raise ValueError("wrong receipt")
                if measure(dest / r["file"], r, a.data, spec) != r["scores"]:
                    raise ValueError("metric mismatch")
            else:
                if a.replay or shutil.disk_usage(a.out).free < 45 * 2**30:
                    raise RuntimeError("missing result or disk reserve")
                if detector is None:
                    detector = (
                        Detector(weights, 384, "cpu")
                        if model == "official"
                        else PairedDetector(weights)
                    )
                dest.mkdir(exist_ok=True)
                path = dest / f"attempt-{time.time_ns()}.jsonl.gz"
                r = infer(
                    model,
                    detector,
                    a.data,
                    spec,
                    spec["frames"] if official else 12,
                    path,
                )
                r["file"] = path.name
                r["scores"] = measure(path, r, a.data, spec)
                save(receipt, r)
            results.append(r)
            print(model, seq, r["scores"]["Car"]["50"], flush=True)
    final = {
        "results": results,
        "summary": summarize(results, seeds) if official else None,
    }
    if a.replay:
        if read(a.out / "summary.json") != final:
            raise ValueError("summary mismatch")
    else:
        save(a.out / "summary.json", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["pilot", "evaluation"])
    for name in ("data", "split", "runs", "official", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--replay", action="store_true")
    main(parser.parse_args())
