"""Evaluate a COCO-pretrained detector at two input sizes on val2017."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detector import CONFIDENCE, MAX_DETECTIONS, NMS_IOU, Detector, xyxy_to_xywh
from examples import export_examples


ROOT = Path(__file__).resolve().parent
WARMUP = 12


def encode_boxes(image_id, boxes, category_ids):
    """Convert original-image xyxy outputs to COCO xywh predictions."""
    return [
        {
            "image_id": image_id,
            "category_id": category_ids[int(class_index)],
            "bbox": list(xyxy_to_xywh(x1, y1, x2, y2)),
            "score": score,
        }
        for x1, y1, x2, y2, score, class_index in boxes
        if x2 > x1 and y2 > y1 and int(class_index) in category_ids
    ]


def read_image(image_dir, metadata):
    path = image_dir / metadata["file_name"]
    contents = np.fromfile(path, dtype=np.uint8)
    expected = metadata["height"], metadata["width"]
    for mode in (cv2.IMREAD_COLOR, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION):
        image = cv2.imdecode(contents, mode)
        if image is not None and image.shape[:2] == expected:
            return image
    raise ValueError(f"Cannot decode {path} with the dimensions in its COCO annotation")


def infer(models, images, image_dir, sizes, category_ids):
    predictions = {size: [] for size in sizes}
    latencies = {size: [] for size in sizes}
    warmup_image = read_image(image_dir, images[0])
    for _ in range(WARMUP):
        for size in sizes:
            models[size].predict(warmup_image)

    for index, item in enumerate(images):
        image = read_image(image_dir, item)
        # Alternate which configuration goes first while reusing the decoded image.
        for size in sizes if index % 2 == 0 else reversed(sizes):
            start = perf_counter()
            boxes = models[size].predict(image)
            latencies[size].append((perf_counter() - start) * 1_000)
            predictions[size].extend(encode_boxes(item["id"], boxes, category_ids))
        if (index + 1) % 250 == 0 or index + 1 == len(images):
            print(f"Inferred {index + 1:,}/{len(images):,} images at {len(sizes)} input size(s)", flush=True)

    return predictions, latencies


def evaluate(coco, prediction_path, image_ids, category_ids=None, *, per_class=False):
    with prediction_path.open(encoding="utf-8") as stream:
        records = json.load(stream)
    if records:
        detected = coco.loadRes(records)
    else:
        # loadRes expects at least one result. Empty results still have a valid AP.
        detected = COCO()
        detected.dataset = {"images": coco.loadImgs(image_ids), "categories": list(coco.cats.values()), "annotations": []}
        detected.createIndex()
    evaluation = COCOeval(coco, detected, "bbox")
    evaluation.params.imgIds = image_ids
    if category_ids is not None:
        evaluation.params.catIds = sorted(category_ids)
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    metric_names = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large")
    scores = dict(zip(metric_names, map(float, evaluation.stats[:6])))
    if per_class:
        scores['AP_by_class'] = {}
        for index, identifier in enumerate(evaluation.params.catIds):
            # Aggregated precision indexed by IoU, recall, category, area and detection cap.
            precision = evaluation.eval['precision'][:, :, index, 0, -1]
            valid = precision[precision >= 0]
            scores['AP_by_class'][coco.cats[identifier]['name']] = float(valid.mean()) if valid.size else None
    return scores


def write_json(path, data, *, indent=None):
    temporary = path.with_suffix(".json.part")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=indent, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "yolo11n.onnx")
    parser.add_argument("--sizes", type=int, nargs=2, default=(640, 960), metavar=("FIRST", "SECOND"))
    parser.add_argument("--device", choices=("auto", "cpu", "dml"), default="auto")
    parser.add_argument("--limit", type=int, help="Evaluate the first N sorted COCO image IDs")
    parser.add_argument("--output", type=Path, help="Directory for metrics, predictions and examples")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if len(set(args.sizes)) != 2 or any(size <= 0 or size % 32 for size in args.sizes):
        parser.error("--sizes requires two distinct positive multiples of 32")

    device = args.device
    if device == "auto":
        device = "dml" if "DmlExecutionProvider" in ort.get_available_providers() else "cpu"
    output = args.output or ROOT / "results"
    if args.output is None and args.limit is not None:
        output /= f"subset-{args.limit}"
    output.mkdir(parents=True, exist_ok=True)

    coco = COCO(str(args.data / "annotations" / "instances_val2017.json"))
    image_ids = sorted(coco.getImgIds())[:args.limit]
    images = coco.loadImgs(image_ids)
    image_dir = args.data / "val2017"

    models = {size: Detector(args.weights, size, device) for size in args.sizes}
    names = models[args.sizes[0]].names
    # COCO category IDs have gaps, unlike the contiguous model indices.
    names_to_coco = {category["name"]: category["id"] for category in coco.cats.values()}
    if set(names.values()) != names_to_coco.keys():
        raise ValueError("The model weights must cover the 80 official COCO classes")
    category_ids = {index: names_to_coco[name] for index, name in names.items()}
    provider = models[args.sizes[0]].provider
    print(f"Running {args.weights.name} on {provider} for {len(images):,} images", flush=True)
    predictions, latencies = infer(models, images, image_dir, args.sizes, category_ids)

    scores = []
    for size in args.sizes:
        path = output / f"predictions_{size}.json"
        write_json(path, predictions[size])
        print(f"\nCOCO bbox evaluation for {size} x {size}", flush=True)
        scores.append({
            "input_size": size,
            **evaluate(coco, path, image_ids),
            "median_ms": float(np.median(latencies[size])),
            "p95_ms": float(np.percentile(latencies[size], 95)),
            "detections": len(predictions[size]),
        })

    examples = export_examples(coco, image_ids, image_dir, predictions, args.sizes, output / "examples")
    write_json(output / "examples" / "index.json", examples, indent=2)
    with args.weights.open("rb") as weights:
        weights_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
    write_json(output / "metrics.json", {
        "dataset": "COCO 2017 validation",
        "images": len(images),
        "image_ids": image_ids if len(images) != len(coco.imgs) else "all",
        "model": args.weights.name,
        "weights_sha256": weights_sha256,
        "execution_provider": provider,
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "confidence": CONFIDENCE,
        "nms_iou": NMS_IOU,
        "max_detections": MAX_DETECTIONS,
        "precision": "FP32",
        "warmup_per_size": WARMUP,
        "runs": scores,
    }, indent=2)
    print(f"\nResults saved to {output.resolve()}")


if __name__ == "__main__":
    main()
