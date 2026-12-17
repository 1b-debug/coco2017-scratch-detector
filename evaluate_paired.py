"""Run the frozen six-class ONNX comparison or recompute from its prediction file."""

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from benchmark import WARMUP, encode_boxes, evaluate, read_image
from detector import Detector
from paired_inference import PairedDetector
from prepare_training import CLASS_NAMES
from pycocotools.coco import COCO
from training_pool import digest


def evaluate_arm(
    data: Path,
    weights: Path,
    output: Path,
    split: str,
    official: bool,
    replay: bool,
    prefix: bool = False,
) -> dict:
    manifest = json.loads((data / "scale/manifest.json").read_bytes())
    labels = data / "annotations/instances_val2017.json"
    coco = COCO(str(labels))
    dev = sorted(manifest["development"]["image_ids"])
    fixed = sorted(manifest["evaluation_image_ids"])
    if (
        len(dev) != 500
        or len(fixed) != 4500
        or sorted(dev + fixed) != sorted(coco.imgs)
    ):
        raise ValueError("invalid validation partition")
    ids = dev if split == "development" else fixed
    by_name = {
        c["name"]: c["id"] for c in coco.cats.values() if c["name"] in CLASS_NAMES
    }
    pred = output / "predictions.json"
    provenance = {
        "split": split,
        "images": len(ids),
        "ids": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "labels": digest(labels),
        "weights": digest(weights),
        "official": official,
        "size": 384,
    }
    detector_class = PairedDetector
    if prefix:
        from prefix_inference import PairedDetector as PrefixDetector

        detector_class = PrefixDetector
        provenance["decoder"] = "official" if official else "ranked-prefix-v1"
    if replay:
        report = json.loads((output / "result.json").read_bytes())
        if (
            any(report[k] != v for k, v in provenance.items())
            or digest(pred) != report["predictions"]
        ):
            raise ValueError("prediction or input mismatch")
    else:
        output.mkdir(parents=True, exist_ok=False)
        cv2.setNumThreads(1)
        start = perf_counter()
        detector = (
            Detector(weights, 384, "cpu") if official else detector_class(weights)
        )
        categories = {
            i: by_name[name] for i, name in detector.names.items() if name in by_name
        }
        if len(categories) != 6:
            raise ValueError("missing category")
        directory = data / "val2017"
        first = read_image(directory, coco.imgs[ids[0]])
        detector.predict(first)
        cold = perf_counter() - start
        for _ in range(WARMUP):
            detector.predict(first)
        timing = []
        io = []
        count = 0
        with pred.open("x", encoding="utf8") as stream:
            stream.write("[")
            for idx, image_id in enumerate(ids):
                start = perf_counter()
                image = read_image(directory, coco.imgs[image_id])
                got = perf_counter()
                boxes = detector.predict(image)
                timing.append((perf_counter() - got) * 1000)
                io.append((got - start) * 1000)
                for record in encode_boxes(image_id, boxes, categories):
                    if count:
                        stream.write(",")
                    stream.write(
                        json.dumps(record, allow_nan=False, separators=(",", ":"))
                    )
                    count += 1
                if (idx + 1) % 250 == 0:
                    print(split, idx + 1, count, flush=True)
            stream.write("]")
        report = {
            **provenance,
            "predictions": digest(pred),
            "boxes": count,
            "cpu": platform.processor(),
            "ort": ort.__version__,
            "threads": 4,
            "warmup": WARMUP,
            "cold_s": cold,
            "fps": 1000 / np.mean(timing),
            "latency_ms": np.percentile(timing, [50, 95]).tolist(),
            "io_ms": np.percentile(io, [50, 95]).tolist(),
            "bytes": weights.stat().st_size,
            "created": datetime.now(UTC).isoformat(),
        }
        np.save(output / "timing.npy", np.column_stack((io, timing)))
    scores = evaluate(coco, pred, ids, list(by_name.values()), per_class=True)
    if replay:
        if scores != report["scores"]:
            raise ValueError("metrics differ from saved report")
    else:
        report["scores"] = scores
        temporary = output / "result.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False))
        temporary.replace(output / "result.json")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--split", choices=("development", "evaluation"), required=True)
    cli.add_argument("--official", action="store_true")
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--prefix", action="store_true")
    print(evaluate_arm(**vars(cli.parse_args()))["scores"])
