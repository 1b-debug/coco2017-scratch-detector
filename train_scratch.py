"""Train YOLO11n from its architecture YAML and export the best checkpoint."""

from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHITECTURE = 'yolo11n.yaml'


def smoke_configuration(data):
    import yaml

    configuration = yaml.safe_load(data.read_text(encoding='utf-8'))
    folder = Path(configuration['path'])
    for split, count in (('train', 80), ('val', 40)):
        entries = (folder / configuration[split]).read_text(encoding='utf-8').splitlines()[:count]
        name = f'smoke-{split}.txt'
        (folder / name).write_text('\n'.join(entries) + '\n', encoding='utf-8')
        configuration[split] = name
    path = folder / 'smoke.yaml'
    path.write_text(yaml.safe_dump(configuration), encoding='utf-8')
    return path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/subset/coco-six.yaml')
    parser.add_argument('--epochs', type=int, default=18)
    parser.add_argument('--imgsz', type=int, default=384)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='0')
    parser.add_argument('--name', default='scratch')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    config_dir = ROOT / '.ultralytics'
    config_dir.mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(config_dir))
    import torch
    from ultralytics import YOLO

    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use a CUDA-enabled PyTorch build, or pass --device cpu.')
    torch.manual_seed(args.seed)
    model = YOLO(ARCHITECTURE)
    if model.ckpt or model.ckpt_path is not None:
        raise RuntimeError('Expected a model created from architecture YAML')

    data = smoke_configuration(args.data) if args.smoke else args.data
    epochs = 1 if args.smoke else args.epochs
    name = f'{args.name}-smoke' if args.smoke else args.name
    provenance = {'architecture': ARCHITECTURE, 'initialization': 'random', 'pretrained': False, 'seed': args.seed}

    def record_initial_weights(trainer):
        digest = hashlib.sha256()
        for key, tensor in trainer.model.state_dict().items():
            digest.update(key.encode('utf-8'))
            digest.update(tensor.detach().cpu().numpy().tobytes())
        provenance['initial_state_sha256'] = digest.hexdigest()
        provenance['device'] = torch.cuda.get_device_name(trainer.device) if trainer.device.type == 'cuda' else 'CPU'
        (trainer.save_dir / 'initialization.json').write_text(json.dumps(provenance, indent=2) + '\n', encoding='utf-8')

    model.add_callback('on_train_start', record_initial_weights)
    model.train(
        data=str(data.resolve()), project=str(ROOT / 'runs'), name=name,
        pretrained=False, seed=args.seed, deterministic=True, device=args.device, amp=False,
        epochs=epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        optimizer='AdamW', lr0=0.003, lrf=0.05, weight_decay=0.0005,
        warmup_epochs=2, mosaic=0.8, close_mosaic=min(3, epochs - 1),
        patience=0, plots=True, save=True, save_period=-1,
    )
    run = Path(model.trainer.save_dir)
    checkpoint = run / 'weights/best.pt'
    assert checkpoint.is_file() and (run / 'results.csv').is_file()
    YOLO(str(checkpoint)).export(
        format='onnx', dynamic=True, opset=17, simplify=False, device='cpu', imgsz=args.imgsz,
    )
    print(f'Completed run: {run}', flush=True)


if __name__ == '__main__':
    main()
