"""Measure the same ONNX checkpoint at different input sizes on a fixed split."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
from pycocotools.coco import COCO

from benchmark import WARMUP, evaluate, infer, write_json
from detector import CONFIDENCE, MAX_DETECTIONS, NMS_IOU, Detector
from evaluate_scale import error_examples
from prepare_training import CLASS_NAMES, ROOT


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=ROOT / 'runs/scale-small/weights/selected.onnx')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/scale/manifest.json')
    parser.add_argument('--split', choices=('development', 'evaluation'), default='development')
    parser.add_argument('--sizes', type=int, nargs='+', default=(384, 640))
    parser.add_argument('--device', choices=('cpu', 'dml'), default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.sizes)) != len(args.sizes) or min(args.sizes) < 32 or any(x % 32 for x in args.sizes):
        parser.error('Input sizes must be unique positive multiples of 32')

    manifest = json.loads(args.manifest.read_bytes())
    development = sorted(manifest['development']['image_ids'])
    evaluation = sorted(manifest['evaluation_image_ids'])
    image_ids = development if args.split == 'development' else evaluation
    annotation_path = args.data / 'annotations/instances_val2017.json'
    coco = COCO(str(annotation_path))
    if (len(development) != 500 or len(evaluation) != 4500 or set(development) & set(evaluation)
            or set(development + evaluation) != set(coco.getImgIds())):
        raise ValueError('Expected the fixed, disjoint 500 / 4,500 validation image lists')

    classes = {row['id']: row['name'] for row in coco.cats.values() if row['name'] in CLASS_NAMES}
    by_name = {name: identifier for identifier, name in classes.items()}
    models = {size: Detector(args.weights, size, args.device) for size in args.sizes}
    category_ids = {index: by_name[name] for index, name in models[args.sizes[0]].names.items() if name in by_name}
    if set(category_ids.values()) != set(classes):
        raise ValueError('The detector must cover all six experiment categories')
    records, timing = infer(models, coco.loadImgs(image_ids), args.data / 'val2017', tuple(args.sizes), category_ids)
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = args.output / 'predictions'
    predictions.mkdir(exist_ok=True)
    report = {
        'split': args.split, 'images': len(image_ids), 'image_ids_sha256': sha256(json.dumps(image_ids).encode()).hexdigest(),
        'weights_sha256': sha256(args.weights.read_bytes()).hexdigest(),
        'annotations_sha256': sha256(annotation_path.read_bytes()).hexdigest(), 'category_ids': by_name,
        'provider': models[args.sizes[0]].provider, 'processor': platform.processor(), 'warmup_per_size': WARMUP,
        'timing_scope': 'preprocess, ONNX forward, and decode/NMS; after image decoding; warmup excluded',
        'confidence': CONFIDENCE, 'nms_iou': NMS_IOU, 'model_max_detections': MAX_DETECTIONS, 'sizes': {},
    }
    for size in args.sizes:
        path = predictions / f'{size}.json'
        write_json(path, records[size])
        report['sizes'][size] = {'metrics': evaluate(coco, path, image_ids, classes, per_class=True),
                                 'median_ms': float(np.median(timing[size])),
                                 'p95_ms': float(np.percentile(timing[size], 95))}
        if args.split == 'development':
            cases = error_examples(coco, records[size], image_ids, classes, manifest['small']['boxes_by_class'])
            write_json(args.output / f'errors_{size}.json', cases, indent=2)
    write_json(args.output / 'metrics.json', report, indent=2)


if __name__ == '__main__':
    main()
