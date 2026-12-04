"""Evaluate matched six-class detector models on the fixed COCO validation split."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO

from benchmark import evaluate, infer, write_json
from detector import CONFIDENCE, MAX_DETECTIONS, NMS_IOU, Detector
from examples import box_iou
from prepare_training import CLASS_NAMES, ROOT
from train_scale import sha256


MODELS = {
    'small': ('runs/scale-small/weights/selected.onnx', 'Random initialization, 2,400 images'),
    'large': ('runs/scale-large/weights/selected.onnx', 'Random initialization, 12,000 images'),
    'round1': ('runs/scratch/weights/best.onnx', 'Random initialization, round 1, 2,400 images'),
    'official': ('weights/yolo11n.onnx', 'Ultralytics pretrained reference'),
}
CASE_SCORE = 0.10
CASE_MATCH = 0.50
CASE_NEAR = 0.10


def error_examples(coco, records, image_ids, classes, train_counts):
    by_image = defaultdict(list)
    for prediction in records:
        if prediction['score'] >= CASE_SCORE:
            by_image[prediction['image_id']].append(prediction)
    counts = {name: Counter() for name in classes.values()}
    picked = {}
    rarest = min(classes.values(), key=lambda name: (train_counts[name], name))
    for image_id in image_ids:
        truth = [ann for ann in coco.imgToAnns[image_id] if not ann['iscrowd'] and min(ann['bbox'][2:]) > 0]
        for target in truth:
            category = target['category_id']
            if category not in classes:
                continue
            name = classes[category]
            candidates = [(box_iou(target['bbox'], prediction['bbox']), prediction)
                          for prediction in by_image[image_id]]
            correct_iou, correct = max(((iou, det) for iou, det in candidates if det['category_id'] == category),
                                       key=lambda item: item[0], default=(0, None))
            wrong_iou, wrong = max(((iou, det) for iou, det in candidates if det['category_id'] != category),
                                   key=lambda item: item[0], default=(0, None))
            if correct_iou >= CASE_MATCH:
                kind, rank, chosen, iou = 'matched', correct_iou, correct, correct_iou
            elif wrong_iou >= CASE_MATCH and not any(
                ann['category_id'] == wrong['category_id'] and box_iou(ann['bbox'], wrong['bbox']) >= CASE_MATCH
                for ann in truth
            ):
                kind, rank, chosen, iou = 'misclassified', wrong_iou, wrong, wrong_iou
            elif correct_iou >= CASE_NEAR:
                kind, rank, chosen, iou = 'localization', correct_iou, correct, correct_iou
            else:
                kind, rank, chosen, iou = 'missed', -max(correct_iou, wrong_iou), None, None
            counts[name][kind] += 1
            buckets = [] if kind == 'matched' else [kind]
            if name == rarest and kind != 'matched':
                buckets.append('rare_class')
            for bucket in buckets:
                score = (rank, target['area'], -image_id, -target['id'])
                if bucket not in picked or score > picked[bucket][0]:
                    info = coco.imgs[image_id]
                    selected = None if chosen is None else {
                        'category': classes[chosen['category_id']], 'bbox': chosen['bbox'],
                        'score': chosen['score'], 'iou': iou,
                    }
                    picked[bucket] = (score, {
                        'kind': kind, 'image_id': image_id, 'annotation_id': target['id'],
                        'category': name, 'area': target['area'], 'ground_truth_bbox': target['bbox'],
                        'image_size': [info['width'], info['height']], 'image_url': info.get('coco_url'),
                        'prediction': selected, 'best_same_class_iou': correct_iou, 'best_other_class_iou': wrong_iou,
                    })
    return {'score_floor': CASE_SCORE, 'match_iou': CASE_MATCH, 'localization_iou_floor': CASE_NEAR,
            'rare_class_by_train_annotation_count': rarest, 'counts': counts,
            'examples': {bucket: case for bucket, (_, case) in picked.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/scale/manifest.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/scale')
    parser.add_argument('--model-root', type=Path, default=ROOT)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--device', choices=('cpu', 'dml'), default='cpu')
    parser.add_argument('--limit', type=int, help='For a local smoke evaluation with a different output folder')
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.output.resolve() == ROOT / 'results/scale'):
        parser.error('Use a positive --limit and a separate --output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / 'predictions'
    raw.mkdir(exist_ok=True)
    args_file = ROOT / 'experiments/scale.json'
    imgsz = json.loads(args_file.read_text(encoding='utf-8'))['optimization']['imgsz']
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    image_ids = manifest['evaluation_image_ids'][:args.limit]
    annotation_path = args.data / 'annotations/instances_val2017.json'
    coco = COCO(str(annotation_path))
    expected = sorted(set(coco.getImgIds()) - set(manifest['development']['image_ids']))
    if manifest['evaluation_image_ids'] != expected:
        raise ValueError('Unexpected evaluation image IDs')
    classes = {row['id']: row['name'] for row in coco.cats.values() if row['name'] in CLASS_NAMES}
    class_ids = {name: category for category, name in classes.items()}
    images = coco.loadImgs(image_ids)
    common = {'dataset': 'COCO val2017', 'images': len(images), 'classes': class_ids, 'resolution': imgsz,
              'image_ids_sha256': hash_bytes(json.dumps(image_ids).encode()).hexdigest(),
              'annotations_sha256': sha256(annotation_path), 'detector_score_floor': CONFIDENCE,
              'nms_iou': NMS_IOU, 'detector_max_detections': MAX_DETECTIONS, 'cocoeval_max_detections': 100}
    for label in args.models:
        file, source = MODELS[label]
        model_path = args.model_root / file
        detector = Detector(model_path, imgsz, args.device)
        mapped = {index: class_ids[name] for index, name in detector.names.items() if name in class_ids}
        if set(mapped.values()) != set(classes):
            raise ValueError(f'{model_path.name} must cover {CLASS_NAMES}')
        print(f'{label}: {source}; provider {detector.provider}', flush=True)
        boxes, latency = infer({imgsz: detector}, images, args.data / 'val2017', (imgsz,), mapped)
        pred_path = raw / f'{label}.json'
        write_json(pred_path, boxes[imgsz])
        report = {
            **common, 'model': label, 'weights_source': source, 'weights_sha256': sha256(model_path),
            'execution_provider': detector.provider, 'median_inference_ms': float(np.median(latency[imgsz])),
            'scores': evaluate(coco, pred_path, image_ids, classes, per_class=True),
        }
        write_json(args.output / f'{label}.json', report, indent=2)
        if label in ('small', 'large'):
            counts = manifest[label]['boxes_by_class']
            cases = error_examples(coco, boxes[imgsz], image_ids, classes, counts)
            write_json(args.output / f'{label}_errors.json', cases, indent=2)
        print(f"{label}: AP {100 * report['scores']['AP']:.2f}", flush=True)


if __name__ == '__main__':
    main()
