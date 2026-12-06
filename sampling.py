"""Prepare a fixed COCO pool and replay the image draws of a sampling run."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import time_ns
from zipfile import ZipFile

import numpy as np

from prepare_training import CLASS_NAMES, ROOT


SIZES = ('small', 'medium', 'large')
POOL_PATH = ROOT / 'results/sampling/pool.json'


def read_ids(path):
    return [int(Path(line).stem) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def partitions(manifest, train, development):
    train_ids, dev_ids, eval_ids = set(train), set(development), set(manifest['evaluation_image_ids'])
    if len(train_ids) != len(train) or len(dev_ids) != len(development):
        raise ValueError('Duplicate IDs in a source split list')
    if train_ids != set(manifest['small']['image_ids']) or dev_ids != set(manifest['development']['image_ids']):
        raise ValueError('The training and development IDs must match the frozen split')
    if train_ids & (dev_ids | eval_ids) or dev_ids & eval_ids:
        raise ValueError('Training, development and evaluation IDs overlap')
    return sorted(train_ids)


def counts_for(pool, image_indices):
    frequencies = np.bincount(np.asarray(image_indices).ravel(), minlength=len(pool['image_ids']))
    counts = np.asarray(pool['counts'], dtype=np.int64)
    instance_totals = np.einsum('i,ics->cs', frequencies, counts)
    present = (counts.sum(axis=2) > 0).astype(np.int64)
    return instance_totals, present.T @ (present * frequencies[:, None])


def size_index(area):
    # COCOeval's small bin includes the boundary. Use exclusive bins for exposure counts.
    return int(area > 32**2) + int(area > 96**2)


def build_pool(archive_path, data):
    manifest = json.loads((data / 'manifest.json').read_bytes())
    ids = partitions(manifest, read_ids(data / 'train_small.txt'), read_ids(data / 'dev.txt'))
    with ZipFile(archive_path) as archive:
        with archive.open('annotations/instances_train2017.json') as stream:
            train = json.load(stream)
    index = {identifier: row for row, identifier in enumerate(ids)}
    classes = {entry['id']: CLASS_NAMES.index(entry['name']) for entry in train['categories']
               if entry['name'] in CLASS_NAMES}
    images = {image['id']: (image['width'], image['height']) for image in train['images'] if image['id'] in index}
    counts = np.zeros((len(ids), len(CLASS_NAMES), len(SIZES)), dtype=np.int64)
    discarded_crowd = discarded_boxes = 0
    for annotation in train['annotations']:
        image_id = annotation['image_id']
        category = annotation['category_id']
        if image_id not in index or category not in classes:
            continue
        if annotation['iscrowd']:
            discarded_crowd += 1
            continue
        width, height = images[image_id]
        x, y, w, h = annotation['bbox']
        if min(width, x + w) <= max(0, x) or min(height, y + h) <= max(0, y):
            discarded_boxes += 1
            continue
        counts[index[image_id], classes[category], size_index(annotation['area'])] += 1
    for identifier, expected in zip(ids, counts.sum(axis=2), strict=True):
        label = data / 'labels/train_small' / f'{identifier:012d}.txt'
        observed = np.bincount([int(line.split()[0]) for line in label.read_text(encoding='utf-8').splitlines()],
                               minlength=len(CLASS_NAMES))
        if not np.array_equal(observed, expected):
            raise ValueError(f'Original annotations and prepared labels differ for {identifier}')
    small = counts[:, :, 0].sum(axis=1)
    pool = {'classes': list(CLASS_NAMES), 'sizes': list(SIZES), 'image_ids': ids, 'counts': counts.tolist(),
            'discarded_crowd': discarded_crowd, 'discarded_boxes': discarded_boxes,
            'small_image_fraction': float(np.mean(small > 0))}
    pool['instances'], pool['class_cooccurrence'] = [value.tolist() for value in counts_for(pool, range(len(ids)))]
    return pool


def load_pool(path, data):
    pool = json.loads(path.read_bytes())
    manifest = json.loads((data / 'manifest.json').read_bytes())
    ids = partitions(manifest, read_ids(data / 'train_small.txt'), read_ids(data / 'dev.txt'))
    if pool['image_ids'] != ids or pool['classes'] != list(CLASS_NAMES) or pool['sizes'] != list(SIZES):
        raise ValueError('Sampling pool does not describe this training split')
    return pool


def draw_plan(pool, strategy, weight, cap, seed, epochs, per_epoch):
    if not 1 <= weight <= cap or strategy not in ('uniform', 'small') or min(epochs, per_epoch) <= 0:
        raise ValueError('Invalid sampling plan')
    small_images = np.asarray(pool['counts'])[:, :, 0].sum(axis=1) > 0
    factors = np.where(small_images, weight, 1.0) if strategy == 'small' else np.ones(len(small_images))
    cumulative = factors.cumsum()
    uniforms = np.random.Generator(np.random.PCG64(seed)).random((epochs, per_epoch))
    return np.searchsorted(cumulative, uniforms * cumulative[-1], side='right')


def plan_sha(pool, plan):
    image_ids = np.asarray(pool['image_ids'], dtype='<i8')[plan]
    return sha256(image_ids.tobytes(order='C')).hexdigest()


def exposure(pool, plan):
    instances, cooccurrence = counts_for(pool, plan)
    unique = int(np.unique(plan).size)
    counts = np.asarray(pool['counts'])
    return {'draws': int(plan.size), 'draw_sequence_sha256': plan_sha(pool, plan),
            'small_image_draws': int(np.count_nonzero(counts[plan, :, 0].sum(axis=-1))),
            'unique_images': unique, 'coverage': unique / len(pool['image_ids']),
            'repeat_fraction': 1 - unique / plan.size,
            'instances_by_class_and_size': instances.tolist(), 'class_cooccurrence': cooccurrence.tolist()}


def resume_steps(path, updates):
    """Keep the steps committed by the last saved epoch. Archive any partial next epoch."""
    rows = path.read_bytes().splitlines(keepends=True) if path.is_file() else []
    prefix = rows[:updates]
    if len(prefix) != updates or any(json.loads(row)['update'] != step
                                      for step, row in enumerate(prefix, 1)):
        raise ValueError('Step history does not match the resume checkpoint')
    if len(rows) > updates:
        path.with_name(f'uncommitted-{time_ns()}.jsonl').write_bytes(b''.join(rows[updates:]))
        pending = path.with_suffix('.tmp')
        pending.write_bytes(b''.join(prefix))
        pending.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/scale')
    parser.add_argument('--annotations', type=Path, default=ROOT / 'data/annotations_trainval2017.zip')
    parser.add_argument('--output', type=Path, default=POOL_PATH)
    args = parser.parse_args()
    pool = build_pool(args.annotations, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(pool, separators=(',', ':')) + '\n', encoding='utf-8')
    print(json.dumps({key: pool[key] for key in ('small_image_fraction', 'instances', 'class_cooccurrence',
                                               'discarded_crowd', 'discarded_boxes')}, indent=2))


if __name__ == '__main__':
    main()
