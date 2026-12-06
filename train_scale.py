"""Train paired detectors with an equal budget of optimizer updates."""

from argparse import ArgumentParser
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

from train_scratch import ARCHITECTURE, ROOT, smoke_configuration


def learning_rate(update, total, warmup, peak, final_fraction):
    if update <= warmup:
        return peak * update / warmup
    progress = (update - warmup) / (total - warmup)
    return peak * (final_fraction + (1 - final_fraction) * (1 + math.cos(math.pi * progress)) / 2)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_copy(source, destination):
    temporary = destination.with_suffix('.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


class PlannedInterruption(Exception):
    pass


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('run', choices=('pilot', 'small', 'large'))
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments/scale.json')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/scale')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs')
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--interrupt-after-epoch', type=int)
    parser.add_argument('--name', help='Use a separate run directory')
    parser.add_argument('--imgsz', type=int, help='Override training image size')
    parser.add_argument('--seed', type=int, help='Override the trainer seed')
    parser.add_argument('--loader-seed-offset', type=int, default=0,
                        help='Offset the stock training loader seed for sample order and augmentation workers')
    parser.add_argument('--initial-weights', type=Path, help='Initialize a fresh optimizer from a local checkpoint')
    parser.add_argument('--select-final', action='store_true', help='Export the checkpoint at the fixed final step')
    parser.add_argument('--sampling', choices=('uniform', 'small'), help='Draw with replacement from the fixed small split')
    parser.add_argument('--sampling-pool', type=Path, default=ROOT / 'results/sampling/pool.json')
    args = parser.parse_args()
    recipe = json.loads(args.config.read_text(encoding='utf-8'))
    plan = recipe['optimization']
    seed = recipe['seed'] if args.seed is None else args.seed
    imgsz = plan['imgsz'] if args.imgsz is None else args.imgsz
    if imgsz < 32 or imgsz % 32:
        parser.error('Training image size must be a positive multiple of 32')
    pilot = args.run == 'pilot'
    run_spec = {'images': 80, 'epochs': 3} if pilot else recipe['runs'][args.run]
    epochs = run_spec['epochs']
    batch = plan['batch']
    if run_spec['images'] % batch:
        parser.error('The dataset size must be divisible by batch size')
    batches = run_spec['images'] // batch
    total = batches * epochs if pilot else plan['expected_updates']
    cadence = batches if pilot else plan['validate_every_updates']
    warmup = 3 if pilot else plan['warmup_updates']
    if total != batches * epochs or total % cadence or cadence % batches or not 0 <= warmup < total:
        parser.error('Epochs must fit the optimizer budget and validation cadence')
    close_mosaic_updates = round(total * plan['close_mosaic_fraction'] / cadence) * cadence
    close_mosaic_epochs = min(epochs - 1, close_mosaic_updates // batches)
    if args.interrupt_after_epoch is not None and not 0 < args.interrupt_after_epoch < epochs:
        parser.error('The interruption must be after a non-final epoch')
    if args.sampling and (args.run != 'small' or args.loader_seed_offset or plan['mosaic'] or close_mosaic_epochs
                          or not args.initial_weights or not args.select_final or args.workers < 1):
        parser.error('Planned sampling requires the small split, local initial weights, fixed final selection, '
                     'at least one dedicated worker, and Mosaic disabled')

    name = args.name or f'scale-{args.run}'
    if Path(name).name != name or name in ('.', '..'):
        parser.error('Run name must be a single directory name')
    run = args.output.resolve() / name
    resumable = run / 'weights/resume.pt'
    selection = run / 'weights/selected.pt'
    audit = run / 'audit.jsonl'
    provenance_path = run / 'initialization.json'
    if args.resume and not resumable.is_file():
        parser.error(f'Resume checkpoint does not exist: {resumable}')
    if not args.resume and run.exists():
        parser.error(f'Run already exists: {run}')

    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
    import torch
    import ultralytics
    from ultralytics import YOLO

    if args.device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use a CUDA-enabled PyTorch build, or pass --device cpu.')

    data = args.data.resolve()
    data_yaml = data / ('small.yaml' if pilot else f'{args.run}.yaml')
    if pilot:
        data_yaml = smoke_configuration(data_yaml)
    split_paths = [data / 'smoke-train.txt', data / 'smoke-val.txt'] if pilot else [
        data / f'train_{args.run}.txt', data / 'dev.txt'
    ]
    # Paths in the split lists are relative to the dataset root.
    inputs = {
        'recipe_sha256': sha256(args.config),
        'lists_sha256': {path.name: sha256(path) for path in split_paths},
        'ultralytics': ultralytics.__version__,
        'torch': str(torch.__version__),
        'seed': seed,
        'batch': batch,
        'images': run_spec['images'],
        'target_updates': total,
    }
    if args.imgsz is not None:
        inputs['training_image_size'] = imgsz
    if args.initial_weights:
        inputs['initial_checkpoint_sha256'] = sha256(args.initial_weights)
    if args.select_final:
        inputs['checkpoint_selection'] = 'fixed final update'
    if args.loader_seed_offset:
        inputs['loader_seed_offset'] = args.loader_seed_offset

    steps_path = run / 'steps.jsonl'
    trainer_class = None
    if args.sampling:
        import numpy as np
        from sampling import draw_plan, exposure, load_pool, read_ids, resume_steps
        from sampling_loader import sampling_trainer

        settings = recipe['sampling']
        pool = load_pool(args.sampling_pool, data)
        if len(pool['image_ids']) != run_spec['images'] or sha256(args.initial_weights) != recipe['source_checkpoint_sha256']:
            raise ValueError('The sampling experiment requires the fixed pool and source checkpoint')
        draws = draw_plan(pool, args.sampling, settings['small_image_weight'], settings['maximum_weight'],
                          seed, epochs, batch * batches)
        stats = exposure(pool, draws)
        inputs['sampling'] = {
            'strategy': args.sampling, 'pool_sha256': sha256(args.sampling_pool),
            'workers': args.workers, 'numpy': np.__version__, 'draw_sequence_sha256': stats['draw_sequence_sha256'],
            'code_sha256': {name: sha256(ROOT / name) for name in ('sampling.py', 'sampling_loader.py', 'train_scale.py')},
        }
    if args.loader_seed_offset:
        from ultralytics.models.yolo.detect import DetectionTrainer

        class SeededDetectionTrainer(DetectionTrainer):
            def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
                loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
                if mode == 'train':
                    # Ultralytics creates this iterator with a fixed seed independent of --seed.
                    if loader.sampler.generator is not loader.generator:
                        raise RuntimeError('Expected the sampler and workers to share the loader generator')
                    loader.generator.manual_seed(loader.generator.initial_seed() + args.loader_seed_offset)
                    loader.reset()
                return loader

        trainer_class = SeededDetectionTrainer

    best_ap = -1.0
    if args.resume:
        provenance = json.loads(provenance_path.read_text(encoding='utf-8'))
        if provenance['inputs'] != inputs:
            raise RuntimeError('Training inputs differ from the original run')
        checkpoint = torch.load(resumable, map_location='cpu', weights_only=False)
        completed_epochs = checkpoint['epoch'] + 1
        del checkpoint
        if selection.is_file():
            selected_checkpoint = torch.load(selection, map_location='cpu', weights_only=False)
            best_ap = float(selected_checkpoint['train_metrics']['metrics/mAP50-95(B)'])
            del selected_checkpoint
        model = YOLO(str(resumable))
    else:
        torch.manual_seed(seed)
        model = YOLO(str(args.initial_weights) if args.initial_weights else ARCHITECTURE)
        if not args.initial_weights and (model.ckpt or model.ckpt_path is not None):
            raise RuntimeError('Expected a model created from its architecture YAML')
        completed_epochs = 0

    updates = completed_epochs * batches
    if args.sampling:
        if args.resume:
            resume_steps(steps_path, updates)
        else:
            run.mkdir(parents=True, exist_ok=True)
            np.save(run / 'draws.npy', np.asarray(pool['image_ids'], dtype='<i8')[draws], allow_pickle=False)
            (run / 'exposure.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')
        trainer_class = sampling_trainer(pool, draws, seed, completed_epochs, batch, run,
                                         set(read_ids(data / 'dev.txt')))
    last_recorded = updates
    start_time = time.perf_counter()
    validate = False

    def record(kind, **fields):
        event = {'event': kind, 'updates': updates, **fields}
        with audit.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
        print(json.dumps(event, allow_nan=False), flush=True)

    def setup(trainer):
        nonlocal start_time
        if trainer.start_epoch != completed_epochs or len(trainer.train_loader) != batches:
            raise RuntimeError('The loader or resumed epoch differs from the planned update budget')
        if trainer.accumulate != 1:
            raise RuntimeError('Expected one optimizer update per training batch')
        restored = max((int(state['step']) for state in trainer.optimizer.state.values()), default=0)
        if restored != updates:
            raise RuntimeError(f'Restored optimizer step {restored} differs from expected step {updates}')
        device = trainer.device
        gpu = device.type == 'cuda'
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
        if not args.resume:
            digest = hashlib.sha256()
            for key, tensor in trainer.model.state_dict().items():
                digest.update(key.encode('utf-8'))
                digest.update(tensor.detach().cpu().numpy().tobytes())
            provenance_path.write_text(json.dumps({
                'architecture': ARCHITECTURE,
                'initialization': 'local checkpoint' if args.initial_weights else 'random',
                'pretrained': bool(args.initial_weights),
                'initial_state_sha256': digest.hexdigest(),
                'inputs': inputs,
                'device': torch.cuda.get_device_name(device) if gpu else 'CPU',
            }, indent=2) + '\n', encoding='utf-8')
        trainer.optimizer.register_step_post_hook(count_step)
        start_time = time.perf_counter()
        record('resume' if args.resume else 'start', epoch=completed_epochs, optimizer_step=restored,
               loader_seed=trainer.train_loader.generator.initial_seed())

    def count_step(optimizer, optimizer_args, optimizer_kwargs):
        nonlocal updates
        updates += 1

    def set_batch_rate(trainer):
        rate = learning_rate(updates + 1, total, warmup, plan['learning_rate'], plan['final_lr_fraction'])
        for group in trainer.optimizer.param_groups:
            group['lr'] = rate

    def record_batch(trainer):
        row = {'update': updates, 'epoch': trainer.epoch + 1, 'image_ids': trainer.batch_image_ids,
               'lr': trainer.optimizer.param_groups[0]['lr'],
               'loss_items': trainer.loss_items.detach().cpu().tolist()}
        with steps_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')

    def set_sampling_epoch(trainer):
        trainer.train_loader.sampler.set_epoch(trainer.epoch)

    def set_validation(trainer):
        nonlocal validate
        validate = updates % cadence == 0
        trainer.args.val = validate

    def save(trainer):
        nonlocal best_ap, last_recorded, start_time
        epoch = trainer.epoch + 1
        if updates != epoch * batches or updates != last_recorded + batches:
            raise RuntimeError(f'Unexpected optimizer update count after epoch {epoch}: {updates}')
        if validate:
            ap = float(trainer.metrics['metrics/mAP50-95(B)'])
            if (updates == total if args.select_final else ap > best_ap):
                atomic_copy(trainer.last, selection)
                best_ap = ap
        else:
            ap = None
        atomic_copy(trainer.last, resumable)
        now = time.perf_counter()
        record('epoch', epoch=epoch, dev_ap=ap, selected_ap=best_ap if best_ap >= 0 else None,
               elapsed_seconds=round(now - start_time, 3), learning_rate=trainer.optimizer.param_groups[0]['lr'],
               peak_allocated_mib=round(torch.cuda.max_memory_allocated(trainer.device) / 2**20, 1)
               if trainer.device.type == 'cuda' else None)
        start_time = now
        last_recorded = updates
        if epoch == args.interrupt_after_epoch:
            raise PlannedInterruption

    model.add_callback('on_train_start', setup)
    model.add_callback('on_train_batch_start', set_batch_rate)
    if args.sampling:
        model.add_callback('on_train_epoch_start', set_sampling_epoch)
        model.add_callback('on_train_batch_end', record_batch)
    model.add_callback('on_train_epoch_end', set_validation)
    model.add_callback('on_model_save', save)
    try:
        if args.resume:
            model.train(trainer=trainer_class, resume=True, device=args.device, workers=args.workers)
        else:
            augmentation = dict(mixup=0.0, cutmix=0.0, copy_paste=0.0) if args.sampling else {}
            model.train(
                trainer=trainer_class, data=str(data_yaml), project=str(run.parent), name=name, exist_ok=True,
                pretrained=bool(args.initial_weights), seed=seed, deterministic=True, device=args.device, amp=False,
                epochs=epochs, imgsz=imgsz, batch=batch, nbs=batch, workers=args.workers,
                optimizer=plan['optimizer'], lr0=plan['learning_rate'], lrf=plan['final_lr_fraction'],
                weight_decay=plan['weight_decay'], warmup_epochs=0, mosaic=plan['mosaic'],
                close_mosaic=close_mosaic_epochs,
                patience=0, plots=False, save=True, val=False, **augmentation,
            )
    except PlannedInterruption:
        record('planned_interruption', checkpoint_sha256=sha256(resumable))
        return 75

    if updates != total or not selection.is_file():
        raise RuntimeError('Training finished without meeting the update and validation requirements')
    onnx_path = Path(YOLO(str(selection)).export(
        format='onnx', dynamic=True, opset=17, simplify=False, device='cpu', imgsz=imgsz,
    ))
    record('complete', dev_ap=best_ap, checkpoint_sha256=sha256(selection), onnx_sha256=sha256(onnx_path))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
