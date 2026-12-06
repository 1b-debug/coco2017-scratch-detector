"""Explain paired AP with COCO's IoU 0.50 assignments at a fixed score floor."""

from collections import defaultdict
import json

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from diagnose_resolution import describe
from examples import box_iou


def diagnose(coco, path, images, categories, floor):
    rows = json.loads(path.read_bytes())
    if rows:
        detections = coco.loadRes(rows)
    else:
        detections = COCO()
        detections.dataset = {'images': coco.loadImgs(images), 'categories': list(coco.cats.values()),
                              'annotations': []}
        detections.createIndex()
    evaluation = COCOeval(coco, detections, 'bbox')
    evaluation.params.imgIds = sorted(images)
    evaluation.params.catIds = sorted(categories)
    evaluation.params.iouThrs = np.array([.50])
    evaluation.evaluate()
    names = {tuple(bounds): name for bounds, name in zip(evaluation.params.areaRng,
                                                        evaluation.params.areaRngLbl, strict=True)}
    counts = {name: {'ground_truth': 0, 'tp': 0, 'fp': 0, 'ious': []} for name in names.values()}
    small_matches = {}
    for example in evaluation.evalImgs:
        if example is None:
            continue
        name = names[tuple(example['aRng'])]
        summary = counts[name]
        keep = (np.asarray(example['dtScores']) >= floor) & ~example['dtIgnore'][0]
        gt_match = example['dtMatches'][0].astype(int)
        true_matches = np.flatnonzero(keep & (gt_match > 0))
        valid = [identifier for identifier, ignore in zip(example['gtIds'], example['gtIgnore'], strict=True)
                 if not ignore]
        summary['ground_truth'] += len(valid)
        summary['tp'] += len(true_matches)
        summary['fp'] += int(np.sum(keep & (gt_match == 0)))
        if name == 'small':
            small_matches.update(dict.fromkeys(valid))
        for index in true_matches:
            target_id = int(gt_match[index])
            prediction = detections.anns[example['dtIds'][index]]
            iou = box_iou(coco.anns[target_id]['bbox'], prediction['bbox'])
            summary['ious'].append(iou)
            if name == 'small':
                small_matches[target_id] = {'bbox': prediction['bbox'], 'score': prediction['score'], 'iou': iou,
                                            'category_id': prediction['category_id']}
    for summary in counts.values():
        summary['fn'] = summary['ground_truth'] - summary['tp']
        ious = summary.pop('ious')
        summary['mean_iou_of_tp'] = float(np.mean(ious)) if ious else None
    return counts, small_matches


def select_cases(coco, matches, prediction_paths, categories, floor):
    uniform, small = matches
    if uniform.keys() != small.keys():
        raise ValueError('The two diagnostic cohorts must contain identical small ground truths')
    recovered = [i for i in uniform if uniform[i] is None and small[i] is not None]
    regressed = [i for i in uniform if uniform[i] is not None and small[i] is None]
    missed = [i for i in uniform if uniform[i] is None and small[i] is None]

    def rank(ids, observations):
        return sorted(ids, key=lambda i: (-observations[i]['score'], -observations[i]['iou'], i))

    good = rank(recovered, small)
    bad = rank(regressed, uniform)
    missed.sort(key=lambda i: (-coco.anns[i]['area'], i))
    relevant_images = {coco.anns[i]['image_id'] for i in (*good, *bad, *missed)}
    predictions = []
    for path in prediction_paths:
        selected = defaultdict(list)
        for row in json.loads(path.read_bytes()):
            if row['image_id'] in relevant_images and row['score'] >= floor:
                selected[row['image_id']].append(row)
        predictions.append(selected)

    def pick(ordered, missing_policy, excluded=None):
        candidates = [i for i in ordered if coco.anns[i]['image_id'] != excluded] or ordered
        for identifier in candidates:
            gt = coco.anns[identifier]
            correct = (row for row in predictions[missing_policy][gt['image_id']]
                       if row['category_id'] == gt['category_id'])
            if not any(box_iou(row['bbox'], gt['bbox']) >= .50 for row in correct):
                return identifier
        return candidates[0] if candidates else None

    positive = pick(good, 0)
    good_image = coco.anns[positive]['image_id'] if positive is not None else None
    negative = pick(bad, 1, good_image)
    picked = {'recovered': positive}
    if negative is not None:
        picked['regressed'] = negative
    else:
        picked['missed_by_both'] = pick(missed, 1, good_image)
    cases = {}
    for label, identifier in picked.items():
        if identifier is None:
            continue
        gt = coco.anns[identifier]
        image_id = gt['image_id']
        annotations = [row for row in coco.imgToAnns[image_id] if not row['iscrowd']]
        cases[label] = {'image_id': image_id, 'annotation_id': identifier, 'category': categories[gt['category_id']],
                        'area': gt['area'], 'ground_truth_bbox': gt['bbox'],
                        'image_size': [coco.imgs[image_id]['width'], coco.imgs[image_id]['height']],
                        'models': {
                            strategy: {'match': mapping[identifier],
                                       **describe(gt, annotations, boxes[image_id], categories)}
                            for strategy, mapping, boxes in zip(('uniform', 'small'), matches, predictions, strict=True)
                        }}
    return {'ground_truths_reviewed': len(uniform), 'recovered': len(recovered), 'regressed': len(regressed),
            'missed_by_both': len(missed), 'examples': cases}
