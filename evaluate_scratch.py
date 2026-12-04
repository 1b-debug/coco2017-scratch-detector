"""Evaluate scratch and official checkpoints on the same six COCO categories."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from benchmark import evaluate, infer, write_json
from detector import Detector
from examples import export_examples
from prepare_training import CLASS_NAMES


ROOT = Path(__file__).resolve().parent


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--scratch', type=Path, default=ROOT / 'runs/scratch/weights/best.onnx')
    parser.add_argument('--official', type=Path, default=ROOT / 'weights/yolo11n.onnx')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/scratch')
    parser.add_argument('--imgsz', type=int, default=384)
    parser.add_argument('--device', choices=('dml', 'cpu'), default='dml')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    coco = COCO(str(args.data / 'annotations/instances_val2017.json'))
    image_ids = sorted(coco.getImgIds())[:args.limit]
    images = coco.loadImgs(image_ids)
    image_dir = args.data / 'val2017'
    classes = {row['name']: row['id'] for row in coco.cats.values() if row['name'] in CLASS_NAMES}
    model_paths = {'Official': args.official, 'Scratch': args.scratch}
    predictions, scores = {}, {}
    for label, path in model_paths.items():
        print(f'Evaluating {label} on {len(images)} images', flush=True)
        model = Detector(path, args.imgsz, args.device)
        model_classes = {index: classes[name] for index, name in model.names.items() if name in classes}
        if set(model_classes.values()) != set(classes.values()):
            raise ValueError(f'{path.name} must cover {CLASS_NAMES}')
        records, latency = infer({args.imgsz: model}, images, image_dir, (args.imgsz,), model_classes)
        predictions[label] = records[args.imgsz]
        path_out = args.output / f'predictions_{label.lower()}.json'
        write_json(path_out, predictions[label])
        scores[label] = {
            **evaluate(coco, path_out, image_ids, classes.values()),
            'median_ms': float(np.median(latency[args.imgsz])),
            'weights_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    examples = export_examples(coco, image_ids, image_dir, predictions, tuple(model_paths), args.output / 'examples',
                               category_ids=set(classes.values()), include_matches=True, small_only=False)
    write_json(args.output / 'examples/index.json', examples, indent=2)
    report = {
        'dataset': 'COCO 2017 validation', 'images': len(images), 'classes': classes,
        'input_size': args.imgsz, 'execution_provider': model.provider, 'runs': scores,
        'example_counts': {key: len(items) for key, items in examples.items()},
    }
    write_json(args.output / 'metrics.json', report, indent=2)
    print(report, flush=True)


if __name__ == '__main__':
    main()
