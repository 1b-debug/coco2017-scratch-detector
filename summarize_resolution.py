"""Check that resolution runs used the same inputs and export a matched evaluation report."""

from argparse import ArgumentParser
from hashlib import sha256 as hash_bytes
import csv
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from summarize_scale import audit_events, verify_list
from train_scale import ROOT, sha256


def checks(run, config, manifest_path, manifest, recipe):
    init = json.loads((run / 'initialization.json').read_bytes())
    inputs = init['inputs']
    if (init['initialization'] != 'local checkpoint' or inputs['initial_checkpoint_sha256'] != recipe['source_checkpoint_sha256']
            or inputs['recipe_sha256'] != sha256(config) or inputs['checkpoint_selection'] != 'fixed final update'):
        raise ValueError(f'{run.name} initialized or selected its weights differently from the protocol')
    for filename, mode in (('train_small.txt', 'small'), ('dev.txt', 'development')):
        verify_list(manifest_path.parent / filename, set(manifest[mode]['image_ids']), inputs['lists_sha256'][filename])
    events = audit_events(run / 'audit.jsonl')
    starts = [row for row in events if row['event'] in ('start', 'resume')]
    loader_seeds = {row.get('loader_seed') for row in starts}
    loader_seeds.discard(None)  # Earlier runs predate loader seed logging.
    if len(loader_seeds) > 1:
        raise ValueError(f'{run.name} changed loader seeds after a restart')
    final = events[-1]
    epochs = {value['epoch']: value for value in events if value['event'] == 'epoch'}
    losses = {}
    with (run / 'results.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            losses[int(row['epoch'])] = sum(float(row[f'train/{key}_loss']) for key in ('box', 'cls', 'dfl'))
    plan = recipe['optimization']
    if (final['event'] != 'complete' or final['updates'] != plan['expected_updates']
            or final['checkpoint_sha256'] != sha256(run / 'weights/selected.pt')
            or final['onnx_sha256'] != sha256(run / 'weights/selected.onnx') or losses.keys() != epochs.keys()):
        raise ValueError(f'{run.name} did not finish training with the planned checkpoint')
    saved_at = [row['updates'] for row in epochs.values() if row['dev_ap'] is not None]
    if saved_at != list(range(plan['validate_every_updates'], final['updates'] + 1, plan['validate_every_updates'])):
        raise ValueError(f'{run.name} missed a scheduled validation')
    return {
        **init, 'actual_epochs': len(epochs), 'optimizer_updates': final['updates'],
        'loader_seed': next(iter(loader_seeds), None),
        'selected_checkpoint_sha256': final['checkpoint_sha256'], 'onnx_sha256': final['onnx_sha256'],
        'train_and_validation_seconds': sum(row['elapsed_seconds'] for row in events if row['event'] == 'epoch'),
        'peak_allocated_cuda_mib': max(row['peak_allocated_mib'] for row in epochs.values()),
    }, [(value['updates'], losses[index], value['dev_ap']) for index, value in epochs.items()]


def plots(output, curves, report):
    colors = {384: '#276285', 640: '#a44232'}
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), layout='constrained')
    for size, seed, entries in curves:
        label = f'{size} train · seed {seed}'
        line = '-' if seed == report['protocol']['seed'] else '--'
        axes[0].plot([row[0] for row in entries], [row[1] for row in entries], line, label=label, color=colors[size])
        valid = [(update, 100 * ap) for update, _, ap in entries if ap is not None]
        axes[1].plot([row[0] for row in valid], [row[1] for row in valid], line, color=colors[size], label=label,
                     marker='o', markersize=2.5)
    axes[0].set(title='Training box, class and DFL losses', ylabel='Sum of losses')
    axes[1].set(title='500 development images at native training size', ylabel='AP (0–100)')
    for axis in axes:
        axis.set_xlabel('Optimizer updates')
        axis.grid(alpha=.19)
        axis.legend(fontsize=8)
    fig.savefig(output / 'learning.svg', metadata={'Date': None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.45), layout='constrained')
    for i, key in enumerate(('AP', 'AP_small', 'bicycle')):
        axis = axes[i]
        series = {seed: [] for seed in (report['protocol']['seed'], report['protocol']['repeat_seed'])}
        for record in report['runs'].values():
            metrics = record['evaluation']['metrics']
            value = metrics['AP_by_class']['bicycle'] if key == 'bicycle' else metrics[key]
            series[record['training']['inputs']['seed']].append((record['training']['inputs']['training_image_size'], value))
        for seed, pairs in series.items():
            pairs.sort()
            axis.plot([row[0] for row in pairs], [100 * row[1] for row in pairs], '-o', label=f'Seed {seed}')
        axis.set(title={'AP': 'Overall AP', 'AP_small': 'Small-object AP', 'bicycle': 'Bicycle AP'}[key],
                 xlabel='Training input size', ylabel='AP (0–100)', xticks=report['protocol']['training_sizes'])
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('4,500 fixed validation images · 640 inference for every run')
    fig.savefig(output / 'matched_evaluation.svg', metadata={'Date': None})
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/resolution')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/resolution.json')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/scale/manifest.json')
    args = parser.parse_args()
    recipe = json.loads(args.config.read_bytes())
    manifest = json.loads(args.manifest.read_bytes())
    split_ids = {'development': sorted(manifest['development']['image_ids']),
                 'evaluation': sorted(manifest['evaluation_image_ids'])}
    split_hashes = {key: hash_bytes(json.dumps(ids).encode()).hexdigest() for key, ids in split_ids.items()}
    diagnosis = json.loads((args.output / 'diagnosis/metrics.json').read_bytes())
    if diagnosis['image_ids_sha256'] != split_hashes['development'] or set(diagnosis['sizes']) != {'384', '640'}:
        raise ValueError('Expected the fixed development-only resolution diagnosis')
    report = {'protocol': recipe, 'split_sha256': split_hashes, 'diagnosis': diagnosis, 'runs': {}}
    source = set()
    size_key = str(recipe['fixed_inference_size'])
    curves = []
    losses_by_size = {}
    repeat_loader_seeds = set()
    for seed in (recipe['seed'], recipe['repeat_seed']):
        for size in recipe['training_sizes']:
            label = f'resolution-{size}-{seed}'
            run = args.runs / label
            destination = args.output / label
            summary, curve = checks(run, args.config, args.manifest, manifest, recipe)
            if (summary['inputs']['seed'], summary['inputs']['training_image_size']) != (seed, size):
                raise ValueError(f'{label} used a different seed or resolution')
            repeated = seed == recipe['repeat_seed']
            if summary['inputs'].get('loader_seed_offset', 0) != int(repeated):
                raise ValueError(f'{label} used an unexpected training loader seed offset')
            training_losses = [loss for _, loss, _ in curve]
            if repeated:
                if summary['loader_seed'] is None or losses_by_size[size] == training_losses:
                    raise ValueError(f'{label} needs a distinct recorded training random stream')
                repeat_loader_seeds.add(summary['loader_seed'])
            else:
                losses_by_size[size] = training_losses
            source.add(summary['initial_state_sha256'])
            record = {'training': summary}
            for split, ids in split_ids.items():
                evaluated = json.loads((destination / split / 'metrics.json').read_bytes())
                if (evaluated['weights_sha256'] != summary['onnx_sha256'] or evaluated['image_ids_sha256'] != split_hashes[split]
                        or evaluated['images'] != len(ids) or list(evaluated['sizes']) != [size_key]
                        or evaluated['provider'] != diagnosis['provider']):
                    raise ValueError(f'{label}/{split} has mismatched evaluation inputs')
                record[split] = evaluated['sizes'][size_key]
            report['runs'][label] = record
            curves.append((size, seed, curve))
            copyfile(run / 'audit.jsonl', destination / 'audit.jsonl')
            copyfile(run / 'results.csv', destination / 'epochs.csv')
    if len(source) != 1:
        raise ValueError('The two training sizes and two seeds must begin from identical model tensors')
    if len(repeat_loader_seeds) != 1:
        raise ValueError('Both repeated runs must use the same loader seed')
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    plots(args.output, curves, report)


if __name__ == '__main__':
    main()
