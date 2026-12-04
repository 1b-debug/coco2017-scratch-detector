"""Verify paired training and evaluation records, then publish compact experiment artifacts."""

from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from train_scale import ROOT, sha256


def audit_events(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def summarize_training(run, evaluation, spec):
    provenance = json.loads((run / 'initialization.json').read_text(encoding='utf-8'))
    audit = audit_events(run / 'audit.jsonl')
    final = audit[-1]
    if final['event'] != 'complete' or final['updates'] != spec['expected_updates']:
        raise ValueError(f'{run.name} did not complete the planned optimizer budget')
    if final['onnx_sha256'] != evaluation['weights_sha256']:
        raise ValueError(f'{run.name} evaluation used a different ONNX model')
    if final['checkpoint_sha256'] != sha256(run / 'weights/selected.pt'):
        raise ValueError(f'{run.name} selected weights differ from the training record')
    epochs = {event['epoch']: event for event in audit if event['event'] == 'epoch'}
    cadence = spec['validate_every_updates']
    development = [event for event in epochs.values() if event['dev_ap'] is not None]
    if [event['updates'] for event in development] != list(range(cadence, final['updates'] + 1, cadence)):
        raise ValueError(f'{run.name} did not validate at the fixed optimizer updates')
    selected = max(development, key=lambda event: event['dev_ap'])
    with (run / 'results.csv').open(encoding='utf-8', newline='') as stream:
        losses = {int(row['epoch']): [float(row[f'train/{name}_loss']) for name in ('box', 'cls', 'dfl')]
                  for row in csv.DictReader(stream)}
    if losses.keys() != epochs.keys() or selected['dev_ap'] != final['dev_ap']:
        raise ValueError(f'{run.name} has inconsistent recorded epochs or selection')
    return {
        **provenance, 'actual_epochs': len(epochs), 'optimizer_updates': final['updates'],
        'selected_epoch': selected['epoch'], 'selected_update': selected['updates'], 'selected_development_ap': final['dev_ap'],
        'train_and_validation_seconds': round(sum(event['elapsed_seconds'] for event in audit if event['event'] == 'epoch'), 3),
        'peak_allocated_cuda_mib': max((event['peak_allocated_mib'] or 0 for event in epochs.values()), default=0),
        'resumed_epochs': [event['epoch'] for event in audit if event['event'] == 'resume'],
        'checkpoint_sha256': final['checkpoint_sha256'], 'onnx_sha256': final['onnx_sha256'],
    }, list(epochs.values()), losses


def plot(output, curves):
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), layout='constrained')
    for key, label, color in (('small', '2,400 images', '#276285'), ('large', '12,000 images', '#a44232')):
        epochs, losses = curves[key]
        axes[0].plot([event['updates'] for event in epochs],
                     [sum(losses[event['epoch']]) for event in epochs], color=color, label=label)
        development = [event for event in epochs if event['dev_ap'] is not None]
        axes[1].plot([event['updates'] for event in development], [100 * event['dev_ap'] for event in development],
                     color=color, label=label, marker='o', markersize=2.5)
    axes[0].set(ylabel='Sum of logged losses', title='Training box, class and DFL losses')
    axes[1].set(ylabel='AP50–95 (0–100)', title='Fixed 500-image development split')
    for axis in axes:
        axis.set_xlabel('Optimizer updates')
        axis.grid(alpha=0.2)
        axis.legend()
    fig.savefig(output / 'learning.svg', metadata={'Date': None})
    plt.close(fig)


def plot_cases(output, cases):
    panels = (('rare_class', 'Rare class'), ('missed', 'Missed object'),
              ('misclassified', 'Wrong class'), ('localization', 'Box offset'))
    fig, axes = plt.subplots(1, len(panels), figsize=(10.6, 3.15), layout='constrained')
    for axis, (kind, heading) in zip(axes, panels):
        axis.set_title(heading, loc='left', fontsize=10, fontweight='bold')
        axis.set_axis_off()
        model = 'large' if kind in cases['large']['examples'] else 'small'
        case = cases[model]['examples'].get(kind)
        if case is None:
            axis.text(0.5, 0.5, 'No eligible example', ha='center', va='center', transform=axis.transAxes)
            continue
        true_box = case['ground_truth_bbox']
        detection = case['prediction']
        rectangles = [(true_box, '#276285', '--')]
        if detection:
            rectangles.append((detection['bbox'], '#a44232', '-'))
        low_x = min(box[0] for box, _, _ in rectangles)
        low_y = min(box[1] for box, _, _ in rectangles)
        high_x = max(box[0] + box[2] for box, _, _ in rectangles)
        high_y = max(box[1] + box[3] for box, _, _ in rectangles)
        pad = 0.20 * max(high_x - low_x, high_y - low_y)
        axis.set(xlim=(low_x - pad, high_x + pad), ylim=(high_y + pad, low_y - pad), aspect='equal')
        for (x, y, width, height), color, style in rectangles:
            axis.add_patch(Rectangle((x, y), width, height, edgecolor=color, facecolor='none',
                                     linewidth=2, linestyle=style))
        sample = '12,000 images' if model == 'large' else '2,400 images'
        info = f"Image {case['image_id']} · {sample}\nGT  {case['category']}"
        if detection:
            iou = f"{detection['iou']:.5f}" if case['kind'] == 'localization' else f"{detection['iou']:.2f}"
            info += f"   Pred  {detection['category']}\nIoU {iou} · score {detection['score']:.2f}"
        else:
            info += '\nNo matching prediction above cutoff'
        axis.text(0.5, -0.09, info, ha='center', va='top', fontsize=8, transform=axis.transAxes)
    fig.suptitle('Annotation (blue dashed) and prediction (red) in the same image coordinates', fontsize=11)
    fig.savefig(output / 'cases.svg', metadata={'Date': None})
    plt.close(fig)


def verify_list(path, expected_ids, digest):
    listed_ids = [int(Path(line).stem) for line in path.read_text(encoding='utf-8').splitlines()]
    if len(listed_ids) != len(expected_ids) or set(listed_ids) != expected_ids or sha256(path) != digest:
        raise ValueError(f'Image list {path.name} does not match the manifest and training log')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/scale.json')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/scale')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/scale/manifest.json')
    parser.add_argument('--reference', type=Path, default=ROOT / 'results/scratch/split_manifest.json')
    args = parser.parse_args()
    recipe = json.loads(args.config.read_text(encoding='utf-8'))
    split = json.loads(args.manifest.read_text(encoding='utf-8'))
    reports = {label: json.loads((args.output / f'{label}.json').read_text(encoding='utf-8'))
               for label in ('small', 'large', 'round1', 'official')}
    common = ('image_ids_sha256', 'annotations_sha256', 'resolution', 'classes', 'execution_provider',
              'detector_score_floor', 'nms_iou', 'detector_max_detections', 'cocoeval_max_detections', 'images')
    if any(any(report[key] != reports['small'][key] for key in common) for report in reports.values()):
        raise ValueError('Evaluation settings did not match for all checkpoints')
    if reports['small']['images'] != recipe['evaluation_images']:
        raise ValueError('Wrong evaluation image count')
    ids = {key: set(split[key]['image_ids']) for key in ('small', 'large', 'development')}
    final = set(split['evaluation_image_ids'])
    if (not ids['small'] < ids['large'] or ids['large'] & (ids['development'] | final)
            or ids['development'] & final or len(final) != recipe['evaluation_images']):
        raise ValueError('Train, development and evaluation split membership does not match the protocol')
    evaluation_ids_digest = hashlib.sha256(json.dumps(split['evaluation_image_ids']).encode()).hexdigest()
    if evaluation_ids_digest != reports['small']['image_ids_sha256']:
        raise ValueError('Evaluated image IDs do not match the split manifest')
    reference_bytes = args.reference.read_bytes().replace(b'\r\n', b'\n')
    reference_digests = {
        'lf': hashlib.sha256(reference_bytes).hexdigest(),
        'crlf': hashlib.sha256(reference_bytes.replace(b'\n', b'\r\n')).hexdigest(),
    }
    if split['reference_manifest_sha256'] not in reference_digests.values():
        raise ValueError('The reference manifest changed beyond its line endings')
    training, curves = {}, {}
    for key in ('small', 'large'):
        run = args.runs / f'scale-{key}'
        summary, epochs, losses = summarize_training(run, reports[key], recipe['optimization'])
        if (summary['inputs']['recipe_sha256'] != sha256(args.config)
                or len(ids[key]) != recipe['runs'][key]['images'] or len(ids[key]) != summary['inputs']['images']
                or len(ids['development']) != recipe['development_images']):
            raise ValueError(f'{key} was trained with different inputs')
        for name, kind in ((f'train_{key}.txt', key), ('dev.txt', 'development')):
            verify_list(args.manifest.parent / name, ids[kind], summary['inputs']['lists_sha256'][name])
        training[key] = summary
        curves[key] = epochs, losses
        shutil.copyfile(run / 'audit.jsonl', args.output / f'{key}_audit.jsonl')
        shutil.copyfile(run / 'results.csv', args.output / f'{key}_epochs.csv')
    if training['small']['initial_state_sha256'] != training['large']['initial_state_sha256']:
        raise ValueError('The two training runs did not share their initial parameter values')
    pilot = args.runs / 'scale-pilot/audit.jsonl'
    events = audit_events(pilot)
    if [(event['event'], event['updates']) for event in events if event['event'] != 'epoch'] != [
        ('start', 0), ('planned_interruption', 5), ('resume', 5), ('complete', 15)
    ]:
        raise ValueError('Missing pilot interruption and resume evidence')
    shutil.copyfile(pilot, args.output / 'pilot_audit.jsonl')
    shutil.copyfile(args.manifest, args.output / 'split_manifest.json')
    report = {'training': training, 'metrics': {label: result['scores'] for label, result in reports.items()},
              'evaluation': {key: reports['small'][key] for key in common}, 'evaluation_note': split['evaluation_note'],
              'split_manifest_sha256': sha256(args.manifest), 'round1_split_manifest_sha256': reference_digests}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    plot(args.output, curves)
    plot_cases(args.output, {key: json.loads((args.output / f'{key}_errors.json').read_text(encoding='utf-8'))
                             for key in ('small', 'large')})


if __name__ == '__main__':
    main()
