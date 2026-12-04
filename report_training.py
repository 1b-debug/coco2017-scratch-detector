"""Export training evidence without local paths, images, or model weights."""

from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import yaml


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('runs/scratch'))
    parser.add_argument('--manifest', type=Path, default=Path('data/subset/manifest.json'))
    parser.add_argument('--output', type=Path, default=Path('results/scratch'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_csv = args.run / 'results.csv'
    with result_csv.open(newline='', encoding='utf-8') as stream:
        rows = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    configuration = yaml.safe_load((args.run / 'args.yaml').read_text(encoding='utf-8'))
    provenance = json.loads((args.run / 'initialization.json').read_text(encoding='utf-8'))
    keys = ('epochs', 'imgsz', 'batch', 'optimizer', 'lr0', 'lrf', 'weight_decay', 'warmup_epochs',
            'mosaic', 'close_mosaic', 'deterministic', 'amp', 'workers', 'pretrained')
    provenance['training'] = {key: configuration[key] for key in keys}
    provenance['actual_epochs'] = len(rows)
    provenance['checkpoint_sha256'] = {
        name: hashlib.sha256((args.run / 'weights' / name).read_bytes()).hexdigest()
        for name in ('best.pt', 'last.pt')
    }
    (args.output / 'training.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')
    copyfile(result_csv, args.output / 'history.csv')
    copyfile(args.manifest, args.output / 'split_manifest.json')

    mpl = plt.rcParams
    mpl['svg.fonttype'] = 'none'
    epochs = [row['epoch'] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout='constrained')
    for loss in ('box_loss', 'cls_loss', 'dfl_loss'):
        axes[0].plot(epochs, [row[f'train/{loss}'] for row in rows], marker='.', label=loss)
    for key, label in (('metrics/mAP50(B)', 'AP50'), ('metrics/mAP50-95(B)', 'AP50-95')):
        axes[1].plot(epochs, [row[key] * 100 for row in rows], marker='.', label=label)
    axes[0].set(title='Training losses', xlabel='Epoch', ylabel='Loss')
    axes[1].set(title='Independent validation subset', xlabel='Epoch', ylabel='AP (0–100)')
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(args.output / 'learning.svg')
    figure.savefig(args.output / 'learning.png', dpi=160)
    plt.close(figure)
    print(f'Exported evidence for {len(rows)} epochs')


if __name__ == '__main__':
    main()
