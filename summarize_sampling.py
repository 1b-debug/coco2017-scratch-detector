"""Verify recorded replacement draws and compare paired COCO sampling runs."""

from argparse import ArgumentParser
from hashlib import sha256 as digest
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from prepare_training import ROOT
from sampling import POOL_PATH, draw_plan, exposure, load_pool
from train_scale import learning_rate, sha256


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def json_digest(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def coverage_by_epoch(plan, pool_size):
    sizes = np.asarray([np.unique(epoch).size for epoch in plan])
    return {'coverage_mean': float(sizes.mean() / pool_size), 'coverage_min': float(sizes.min() / pool_size),
            'coverage_max': float(sizes.max() / pool_size), 'repeat_fraction_mean': float(1 - sizes.mean() / plan.shape[1])}


def audit_run(run, label, config, pool_path, pool, recipe, seed, strategy, manifest, annotations):
    params = recipe['optimization']
    expected_steps = params['expected_updates']
    epochs = recipe['runs']['small']['epochs']
    draws_per_epoch = recipe['runs']['small']['images']
    batch = params['batch']
    knobs = recipe['sampling']
    plan = draw_plan(pool, strategy, knobs['small_image_weight'], knobs['maximum_weight'], seed, epochs, draws_per_epoch)
    stats = exposure(pool, plan)
    ids = np.asarray(pool['image_ids'], dtype='<i8')[plan].ravel()
    init = json.loads((run / 'initialization.json').read_bytes())
    trace = init['inputs']
    sampling = trace['sampling']
    expected = (seed, params['imgsz'], batch, expected_steps, recipe['source_checkpoint_sha256'], sha256(config),
                strategy, sha256(pool_path), stats['draw_sequence_sha256'])
    obtained = (trace['seed'], trace['training_image_size'], trace['batch'], trace['target_updates'],
                trace['initial_checkpoint_sha256'], trace['recipe_sha256'], sampling['strategy'],
                sampling['pool_sha256'], sampling['draw_sequence_sha256'])
    if expected != obtained or trace['checkpoint_selection'] != 'fixed final update':
        raise ValueError(f'{label} used a different protocol')

    steps = (run / 'steps.jsonl').read_text(encoding='utf-8').splitlines()
    if len(steps) != expected_steps or not np.array_equal(np.load(run / 'draws.npy').ravel(), ids):
        raise ValueError(f'{label} violated the planned sample or update budget')
    offset = 0
    for index, line in enumerate(steps, 1):
        step = json.loads(line)
        rate = learning_rate(index, expected_steps, params['warmup_updates'], params['learning_rate'],
                             params['final_lr_fraction'])
        if (step['update'] != index or step['epoch'] != offset // draws_per_epoch + 1
                or step['image_ids'] != ids[offset:offset + batch].tolist() or step['lr'] != rate):
            raise ValueError(f'{label} used an unexpected batch or rate at update {index}')
        offset += batch
    if stats != json.loads((run / 'exposure.json').read_bytes()):
        raise ValueError(f'{label} exposure report disagrees with its actual draw sequence')

    audit = [json.loads(line) for line in (run / 'audit.jsonl').read_text(encoding='utf-8').splitlines()]
    records = [row for row in audit if row['event'] == 'epoch']
    last = audit[-1]
    if (last['event'] != 'complete' or last['updates'] != expected_steps or len(records) != epochs
            or last['checkpoint_sha256'] != sha256(run / 'weights/selected.pt')
            or last['onnx_sha256'] != sha256(run / 'weights/selected.onnx')):
        raise ValueError(f'{label} has no verified final checkpoint')
    worker_records = [json.loads(path.read_bytes()) for path in sorted((run / 'workers').glob('*.json'))]
    first_worker_seeds = [row['torch_seed'] for row in worker_records if row['start_epoch'] == 0]
    if len(first_worker_seeds) != sampling['workers'] or len(set(first_worker_seeds)) != len(first_worker_seeds):
        raise ValueError(f'{label} has no verified independent worker seeds')
    result = {'initialization': init, 'exposure': stats, 'per_epoch_coverage': coverage_by_epoch(plan, len(pool['image_ids'])),
              'worker_seeds': worker_records,
              'updates': expected_steps, 'epochs': epochs, 'seconds': sum(row['elapsed_seconds'] for row in records),
              'peak_allocated_mib': max(row['peak_allocated_mib'] for row in records),
              'checkpoint_sha256': last['checkpoint_sha256'], 'onnx_sha256': last['onnx_sha256']}
    for split, set_ids in (('development', manifest['development']['image_ids']),
                           ('evaluation', manifest['evaluation_image_ids'])):
        measured = json.loads((run / split / 'metrics.json').read_bytes())
        ids_digest = digest(json.dumps(sorted(set_ids)).encode()).hexdigest()
        if (measured['images'] != len(set_ids) or measured['image_ids_sha256'] != ids_digest
                or measured['weights_sha256'] != last['onnx_sha256'] or measured['annotations_sha256'] != annotations
                or measured['provider'] != 'CPUExecutionProvider' or list(measured['sizes']) != [str(recipe['fixed_inference_size'])]):
            raise ValueError(f'{label} was measured on another model, split or runtime')
        if (measured['confidence'], measured['nms_iou'], measured['model_max_detections']) != (.001, .70, 300):
            raise ValueError(f'{label} did not use the fixed confidence, NMS and detection caps')
        result[split] = measured['sizes'][str(recipe['fixed_inference_size'])]
    return result


def compare(runs):
    values = {}
    for split in ('development', 'evaluation'):
        low, high = (runs[policy][split]['metrics'] for policy in ('uniform', 'small'))
        values[split] = {key: high[key] - low[key] for key in low if key != 'AP_by_class'}
        values[split]['AP_by_class'] = {key: high['AP_by_class'][key] - value for key, value in low['AP_by_class'].items()}
    return values


def collect(args):
    from pycocotools.coco import COCO
    from sampling_diagnostics import diagnose, select_cases

    recipe = json.loads(args.config.read_bytes())
    pool = load_pool(args.pool, args.data / 'scale')
    manifest = json.loads((args.data / 'scale/manifest.json').read_bytes())
    coco_path = args.data / 'annotations/instances_val2017.json'
    annotations = sha256(coco_path)
    evaluation_ids = sorted(manifest['evaluation_image_ids'])
    floor = recipe['sampling']['diagnostic_score']
    coco = COCO(str(coco_path))
    categories = {identifier: row['name'] for identifier, row in coco.cats.items() if row['name'] in pool['classes']}
    report = {'protocol': recipe, 'pool_sha256': sha256(args.pool), 'pool_json_sha256': json_digest(pool),
              'annotation_sha256': annotations,
              'runs': {}, 'paired_deltas': {}, 'diagnostic': {}}
    labels = {}
    for seed in (recipe['seed'], recipe['repeat_seed']):
        key = str(seed)
        entries, diagnostics, matches, predictions = {}, {}, [], []
        for policy in ('uniform', 'small'):
            label = f'sampling-{seed}-{policy}'
            run = args.runs / label
            entries[policy] = audit_run(run, label, args.config, args.pool, pool, recipe, seed, policy,
                                        manifest, annotations)
            path = run / 'evaluation/predictions/640.json'
            summary, observed = diagnose(coco, path, evaluation_ids, categories, floor)
            diagnostics[policy] = summary
            matches.append(observed)
            predictions.append(path)
            labels[label] = run
            print('Verified', label, flush=True)
        def prefix(run):
            return [row['torch_seed'] for row in run['worker_seeds'] if row['start_epoch'] == 0]
        a, b = entries['uniform'], entries['small']
        if prefix(a) != prefix(b) or a['exposure']['draws'] != b['exposure']['draws']:
            raise ValueError('The paired runs must use the same worker seed and sample budget')
        report['runs'][key] = entries
        report['paired_deltas'][key] = compare(entries)
        report['diagnostic'][key] = diagnostics
        if seed == recipe['seed']:
            report['cases'] = select_cases(coco, matches, predictions, categories, floor)
    all_runs = [run for pair in report['runs'].values() for run in pair.values()]
    if len({run['initialization']['initial_state_sha256'] for run in all_runs}) != 1:
        raise ValueError('The runs started from different model tensors')
    split_signatures = {json.dumps(run['initialization']['inputs']['lists_sha256'], sort_keys=True) for run in all_runs}
    code_signatures = {json.dumps(run['initialization']['inputs']['sampling']['code_sha256'], sort_keys=True)
                       for run in all_runs}
    if len(split_signatures) != 1 or len(code_signatures) != 1:
        raise ValueError('The training pools or sampler code changed between runs')
    left, right = (report['runs'][str(seed)]['uniform'] for seed in (recipe['seed'], recipe['repeat_seed']))
    if prefix(left) == prefix(right) or left['exposure']['draw_sequence_sha256'] == right['exposure']['draw_sequence_sha256']:
        raise ValueError('The repeat must change both the draw and worker streams')
    args.output.mkdir(parents=True, exist_ok=True)
    for label, run in labels.items():
        destination = args.output / label
        destination.mkdir(exist_ok=True)
        copyfile(run / 'audit.jsonl', destination / 'audit.jsonl')
        copyfile(run / 'results.csv', destination / 'epochs.csv')
    write(args.output / 'summary.json', report)
    return report


def replay_public(args):
    report = json.loads((args.output / 'summary.json').read_bytes())
    pool = json.loads(args.pool.read_bytes())
    recipe = report['protocol']
    if report['pool_json_sha256'] != json_digest(pool):
        raise ValueError('The released sampling pool has changed')
    for seed, runs in report['runs'].items():
        for policy, run in runs.items():
            knobs = recipe['sampling']
            sizes = recipe['runs']['small']
            plan = draw_plan(pool, policy, knobs['small_image_weight'], knobs['maximum_weight'], int(seed),
                             sizes['epochs'], sizes['images'])
            if exposure(pool, plan) != run['exposure']:
                raise ValueError(f'Could not reproduce exposure for {seed}/{policy}')
            if coverage_by_epoch(plan, len(pool['image_ids'])) != run['per_epoch_coverage']:
                raise ValueError(f'Could not reproduce coverage for {seed}/{policy}')
        if compare(runs) != report['paired_deltas'][seed]:
            raise ValueError(f'Could not reproduce AP differences for seed {seed}')
    return report


def main():
    from sampling_visuals import render_cases

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/sampling.json')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs/sampling-study')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--pool', type=Path, default=POOL_PATH)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/sampling')
    parser.add_argument('--replay-public', action='store_true', help='Recompute published draws, deltas and demo without weights')
    args = parser.parse_args()
    report = replay_public(args) if args.replay_public else collect(args)
    render_cases(report, args.output / 'cases.svg')
    print('Sampling exposure and paired results verified')


if __name__ == '__main__':
    main()
