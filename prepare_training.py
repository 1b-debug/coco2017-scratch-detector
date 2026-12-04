"""Build deterministic six-class COCO train/validation subsets for YOLO."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from random import Random
from shutil import copyfile
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ('person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck')
SOURCES = ('https://s3.amazonaws.com/images.cocodataset.org', 'http://images.cocodataset.org')


def complete_image(payload):
    if payload.startswith(b'\xff\xd8'):
        return payload.endswith(b'\xff\xd9')
    # Some official train2017 paths end in .jpg but contain a PNG bitstream.
    return payload.startswith(b'\x89PNG\r\n\x1a\n') and payload.endswith(b'\x00\x00\x00\x00IEND\xaeB`\x82')


def choose_images(dataset, count, seed, quota, required_ids=()):
    coco_ids = {row['name']: row['id'] for row in dataset['categories']}
    class_by_id = {coco_ids[name]: index for index, name in enumerate(CLASS_NAMES)}
    images = {row['id']: row for row in dataset['images']}
    labels = defaultdict(list)
    candidates = defaultdict(set)
    for row in dataset['annotations']:
        category, image_id = row['category_id'], row['image_id']
        if category not in class_by_id or row['iscrowd']:
            continue
        image = images[image_id]
        width, height = image['width'], image['height']
        x, y, w, h = row['bbox']
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(width, x + w), min(height, y + h)
        if x2 <= x1 or y2 <= y1:
            continue
        label = class_by_id[category]
        box = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
        labels[image_id].append((label, box))
        candidates[label].add(image_id)

    rng = Random(seed)
    selected = set(required_ids)
    if len(selected) > count or not selected.issubset(labels):
        raise ValueError('Required image IDs must have usable labels and fit in the requested subset')
    for class_id in sorted(candidates, key=lambda key: (len(candidates[key]), key)):
        pool = sorted(candidates[class_id] - selected)
        selected.update(rng.sample(pool, min(quota, len(pool), count - len(selected))))
    selected.update(rng.sample(sorted(labels.keys() - selected), count - len(selected)))
    return [(images[key], labels[key]) for key in sorted(selected)]


def populate(items, work, images, split, source_split, workers, reuse_dir=None):
    image_dir, label_dir = work / 'images' / split, work / 'labels' / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    def stage(item):
        image, labels = item
        name = image['file_name']
        target = image_dir / name
        if not target.exists():
            local = images / source_split / name
            if reuse_dir is not None and (reuse_dir / name).is_file():
                local = reuse_dir / name
            temporary = target.with_suffix('.part')
            if local.is_file():
                try:
                    os.link(local, temporary)
                except OSError:
                    copyfile(local, temporary)
            else:
                for attempt in range(6):
                    try:
                        url = f'{SOURCES[attempt % len(SOURCES)]}/{source_split}/{name}'
                        with urlopen(url, timeout=25) as reply:
                            payload = reply.read()
                        if not complete_image(payload):
                            raise ValueError(f'Invalid or incomplete image at {url}')
                        temporary.write_bytes(payload)
                        break
                    except (OSError, ValueError):
                        if attempt == 5:
                            raise
            temporary.replace(target)
        label_file = label_dir / f'{target.stem}.txt'
        content = ''.join(f'{index} ' + ' '.join(f'{value:.7f}' for value in box) + '\n' for index, box in labels)
        label_file.write_text(content, encoding='utf-8')
        return image['id'], Counter(CLASS_NAMES[index] for index, _ in labels)

    totals, ids = Counter(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for image_id, counts in pool.map(stage, items):
            ids.append(image_id)
            totals.update(counts)
            if len(ids) % 100 == 0 or len(ids) == len(items):
                print(f'{split}: {len(ids)}/{len(items)} images', flush=True)
    (work / f'{split}.txt').write_text(''.join(f'./images/{split}/{row["file_name"]}\n' for row, _ in items), encoding='utf-8')
    return {'images': len(ids), 'boxes_by_class': dict(totals), 'image_ids': ids}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'subset')
    parser.add_argument('--train', type=int, default=2400)
    parser.add_argument('--val', type=int, default=500)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--workers', type=int, default=18)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {'seed': args.seed, 'classes': CLASS_NAMES}
    with ZipFile(args.data / 'annotations_trainval2017.zip') as archive:
        for split, source, count, quota in (('train', 'train2017', args.train, 120), ('val', 'val2017', args.val, 35)):
            with archive.open(f'annotations/instances_{source}.json') as stream:
                data = json.load(stream)
            items = choose_images(data, count, args.seed, quota=min(quota, max(1, count // 12)))
            del data
            report[split] = populate(items, output, args.data, split, source, args.workers)
    assert set(report['train']['image_ids']).isdisjoint(report['val']['image_ids'])
    (output / 'coco-six.yaml').write_text(
        f'path: {json.dumps(output.as_posix())}\ntrain: train.txt\nval: val.txt\nnames: {json.dumps(CLASS_NAMES)}\n',
        encoding='utf-8',
    )
    (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
