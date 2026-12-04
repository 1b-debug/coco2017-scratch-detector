"""Stage nested train2017 subsets and freeze disjoint development/evaluation IDs."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from prepare_training import CLASS_NAMES, ROOT, choose_images, populate


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_split(archive, split):
    with archive.open(f'annotations/instances_{split}.json') as stream:
        return json.load(stream)


def write_config(output, run, train):
    (output / f'{run}.yaml').write_text(
        f'path: {json.dumps(output.resolve().as_posix())}\ntrain: {train}\nval: dev.txt\n'
        f'names: {json.dumps(CLASS_NAMES)}\n', encoding='utf-8',
    )


def prepare(data, output, phase, workers, baseline):
    spec = json.loads((ROOT / 'experiments/scale.json').read_text(encoding='utf-8'))
    seed = spec['seed']
    old = json.loads(baseline.read_text(encoding='utf-8'))
    small_ids = old['train']['image_ids']
    dev_ids = old['val']['image_ids']
    if len(set(small_ids)) != spec['runs']['small']['images'] or len(set(dev_ids)) != spec['development_images']:
        raise ValueError('Unexpected reference split counts')

    output.mkdir(parents=True, exist_ok=True)
    legacy_images = data / 'subset' / 'images'
    manifest_path = output / 'manifest.json'
    with ZipFile(data / 'annotations_trainval2017.zip') as archive:
        training = read_split(archive, 'train2017')
        if phase in ('small', 'all'):
            items = choose_images(training, len(small_ids), seed, quota=0, required_ids=small_ids)
            small = populate(items, output, data, 'train_small', 'train2017', workers, legacy_images / 'train')
            validation = read_split(archive, 'val2017')
            items = choose_images(validation, len(dev_ids), seed, quota=0, required_ids=dev_ids)
            dev = populate(items, output, data, 'dev', 'val2017', workers, legacy_images / 'val')
            evaluation_ids = sorted({item['id'] for item in validation['images']} - set(dev_ids))
            if len(evaluation_ids) != spec['evaluation_images'] or set(small_ids) & (set(dev_ids) | set(evaluation_ids)):
                raise ValueError('Unexpected train, development, or evaluation partition')
            manifest = {
                'seed': seed, 'classes': list(CLASS_NAMES),
                'reference_manifest_sha256': hashlib.sha256(baseline.read_bytes()).hexdigest(),
                'small': small, 'development': dev, 'evaluation_image_ids': evaluation_ids,
                'evaluation_note': spec['evaluation_note'],
            }
            write_json(manifest_path, manifest)
            write_config(output, 'small', 'train_small.txt')
        if phase in ('large', 'all'):
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if manifest['small']['image_ids'] != sorted(small_ids) or manifest['development']['image_ids'] != sorted(dev_ids):
                raise ValueError('Prepare the small split before extending this manifest')
            items = choose_images(training, spec['runs']['large']['images'], seed + 1, quota=0, required_ids=small_ids)
            seen = set(small_ids)
            extra = populate([item for item in items if item[0]['id'] not in seen], output, data,
                             'train_extra', 'train2017', workers)
            all_ids = sorted(small_ids + extra['image_ids'])
            counts = Counter(manifest['small']['boxes_by_class']) + Counter(extra['boxes_by_class'])
            manifest['large'] = {'images': len(all_ids), 'image_ids': all_ids, 'boxes_by_class': dict(counts),
                                 'extension_seed': seed + 1}
            lists = (output / 'train_small.txt', output / 'train_extra.txt')
            (output / 'train_large.txt').write_text(''.join(path.read_text(encoding='utf-8') for path in lists),
                                                    encoding='utf-8')
            write_json(manifest_path, manifest)
            write_config(output, 'large', 'train_large.txt')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=ROOT / 'data' / 'scale')
    parser.add_argument('--reference', type=Path, default=ROOT / 'results' / 'scratch' / 'split_manifest.json')
    parser.add_argument('--phase', choices=('small', 'large', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=18)
    args = parser.parse_args()
    prepare(args.data, args.output, args.phase, args.workers, args.reference)


if __name__ == '__main__':
    main()
