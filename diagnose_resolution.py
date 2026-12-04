"""Find matched-image examples in the development resolution sweep."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from pycocotools.coco import COCO

from benchmark import write_json
from examples import box_iou
from prepare_training import ROOT


def describe(ground_truth, annotations, predictions, names):
    matches = [(box_iou(ground_truth['bbox'], record['bbox']), record) for record in predictions]
    category = ground_truth['category_id']

    def strongest(same):
        selected = [(iou, record) for iou, record in matches if (record['category_id'] == category) == same]
        if not selected:
            return None
        iou, record = max(selected, key=lambda item: (item[0], item[1]['score']))
        genuine_other = any(other['category_id'] == record['category_id']
                            and box_iou(other['bbox'], record['bbox']) >= .5 for other in annotations)
        return {'bbox': record['bbox'], 'category': names[record['category_id']], 'score': record['score'],
                'iou': iou, 'overlaps_matching_annotation': genuine_other}

    return {'same_class': strongest(True), 'other_class': strongest(False)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', type=Path, default=ROOT / 'results/resolution/diagnosis')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/scale/manifest.json')
    args = parser.parse_args()
    floor, match = 0.10, 0.50
    meta = json.loads((args.diagnosis / 'metrics.json').read_bytes())
    if meta['split'] != 'development':
        raise ValueError('Cases are selected on the development split only')
    names = {value: key for key, value in meta['category_ids'].items()}
    coco = COCO(str(args.data / 'annotations/instances_val2017.json'))
    ids = json.loads(args.manifest.read_bytes())['development']['image_ids']
    by_images = {}
    for size in (384, 640):
        frames = defaultdict(list)
        for prediction in json.loads((args.diagnosis / f'predictions/{size}.json').read_bytes()):
            if prediction['score'] >= floor:
                frames[prediction['image_id']].append(prediction)
        by_images[size] = frames
    picked = {}
    for identifier in sorted(ids):
        annotations = [row for row in coco.imgToAnns[identifier] if not row['iscrowd'] and min(row['bbox'][2:]) > 0]
        for target in annotations:
            if target['category_id'] not in names:
                continue
            scores = {size: describe(target, annotations, frames[identifier], names) for size, frames in by_images.items()}
            low, high = ((scores[size]['same_class'] or {}).get('iou', 0) for size in (384, 640))
            other = scores[640]['other_class']
            ranks = {}
            if target['area'] < 32**2 and low < match <= high:
                ranks['recovered_small'] = high - low
            if target['area'] < 32**2 and max(low, high, (other or {}).get('iou', 0)) < 0.10:
                ranks['missed_small_at_both_sizes'] = target['area']
            if other and other['iou'] >= match > high and not other['overlaps_matching_annotation']:
                ranks['wrong_class_at_640'] = other['iou']
            if low < match and .20 <= high <= .45 and (other or {}).get('iou', 0) < match:
                ranks['box_offset_at_640'] = scores[640]['same_class']['score']
            for kind, rank in ranks.items():
                if kind not in picked or rank > picked[kind][0]:
                    picked[kind] = rank, {'image_id': identifier, 'annotation_id': target['id'],
                                         'category': names[target['category_id']], 'area': target['area'],
                                         'ground_truth_bbox': target['bbox'], 'detections': scores}
    write_json(args.diagnosis / 'paired_cases.json', {'minimum_display_score': floor, 'match_iou': match,
               'examples': {kind: case for kind, (_, case) in picked.items()}}, indent=2)


if __name__ == '__main__':
    main()
