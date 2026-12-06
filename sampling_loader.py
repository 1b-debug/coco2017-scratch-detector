"""Use planned replacement draws with the existing Ultralytics detector trainer."""

from functools import partial
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from ultralytics.data.build import seed_worker
from ultralytics.models.yolo.detect import DetectionTrainer


class EpochSampler(Sampler):
    def __init__(self, indices, start_epoch):
        self.indices = indices
        self.epoch = start_epoch

    def __len__(self):
        return self.indices.shape[1]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        return iter(self.indices[self.epoch].tolist())


def init_worker(worker_id, directory, start_epoch):
    seed_worker(worker_id)
    path = directory / f'epoch-{start_epoch:02d}-worker-{worker_id}.json'
    path.write_text(json.dumps({'worker': worker_id, 'start_epoch': start_epoch,
                                'torch_seed': torch.initial_seed(),
                                'python_numpy_seed': torch.initial_seed() % 2**32}) + '\n', encoding='utf-8')


def sampling_trainer(pool, plan, seed, start_epoch, batch_size, directory, development):
    expected = np.asarray(pool['image_ids'], dtype='<i8')[plan]
    worker_dir = directory / 'workers'
    worker_dir.mkdir(parents=True, exist_ok=True)

    class SamplingTrainer(DetectionTrainer):
        sample_cursor = start_epoch * plan.shape[1]
        batch_image_ids = None

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
            if mode != 'train':
                loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
                if {int(Path(path).stem) for path in loader.dataset.im_files} != development:
                    raise ValueError('Validation loader does not match the development split')
                return loader
            if rank != -1 or self.args.close_mosaic:
                raise ValueError('Planned sampling supports a single process with Mosaic closed')
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            lookup = {int(Path(path).stem): index for index, path in enumerate(dataset.im_files)}
            if len(dataset) != len(pool['image_ids']) or set(lookup) != set(pool['image_ids']):
                raise ValueError('The loader must contain every image in the sampling pool exactly once')
            for identifier, counts in zip(pool['image_ids'], pool['counts'], strict=True):
                observed = np.bincount(dataset.labels[lookup[identifier]]['cls'].ravel().astype(int),
                                       minlength=len(pool['classes']))
                if not np.array_equal(observed, np.sum(counts, axis=1)):
                    raise ValueError(f'Loaded category counts differ from the audited labels for {identifier}')
            indices = np.asarray([lookup[image_id] for image_id in pool['image_ids']])[plan]
            workers = min(os.cpu_count() // max(torch.cuda.device_count(), 1), self.args.workers)
            generator = torch.Generator().manual_seed(seed + start_epoch * 1_000_003)
            return DataLoader(dataset, batch_size=batch_size, sampler=EpochSampler(indices, start_epoch),
                              generator=generator, collate_fn=dataset.collate_fn, num_workers=workers,
                              prefetch_factor=4 if workers else None, persistent_workers=bool(workers),
                              pin_memory=torch.cuda.is_available(),
                              worker_init_fn=partial(init_worker, directory=worker_dir, start_epoch=start_epoch))

        def preprocess_batch(self, batch):
            ids = [int(Path(path).stem) for path in batch['im_file']]
            end = self.sample_cursor + batch_size
            planned = expected.ravel()[self.sample_cursor:end].tolist()
            if ids != planned:
                raise RuntimeError(f'Draw plan differs at {self.sample_cursor}: expected {planned}, received {ids}')
            self.sample_cursor = end
            self.batch_image_ids = ids
            return super().preprocess_batch(batch)

    return SamplingTrainer
