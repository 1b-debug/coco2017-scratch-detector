"""Limited supervised transfer using the official YOLOX SimOTA assignments."""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import Indoor
from .engine import prepare, SIZE
from .models import detector
from .pilot import configure, validate
from .score import score


def batch(data, ids):
    pixels = np.stack([prepare(data.image(i))[0] for i in ids])
    boxes = [data.labels(i) for i in ids]
    targets = np.zeros((len(ids), max(1, max(map(len, boxes))), 5), np.float32)
    for i, labels in enumerate(boxes):
        for j, (cat, x, y, w, h) in enumerate(labels):
            targets[i, j, 0] = {1: 0, 62: 56}[cat]
            targets[i, j, 1:] = np.array([x + w / 2, y + h / 2, w, h]) * SIZE / 640
    return torch.from_numpy(pixels).cuda(), torch.from_numpy(targets).cuda()


def optimizer(net):
    net.requires_grad_(False)
    params = net.head.cls_preds.requires_grad_(True).parameters()
    return torch.optim.AdamW(params, lr=0.0001, weight_decay=0.0)


def update(net, opt, images, targets):
    # Only the wrapper and head select the training loss. BN stays in eval mode.
    net.eval()
    net.training = net.head.training = True
    opt.zero_grad(set_to_none=True)
    loss = net(images, targets)["cls_loss"]
    if not loss.isfinite():
        raise FloatingPointError("nonfinite classification loss")
    loss.backward()
    for p in net.head.cls_preds.parameters():
        p.grad[1:56] = 0
        p.grad[57:] = 0
    norm = torch.nn.utils.clip_grad_norm_(
        net.head.cls_preds.parameters(), 10, error_if_nonfinite=True
    )
    opt.step()
    return [loss.item(), norm.item()]


def trial(root, out):
    configure()
    data = Indoor(root)
    ids = [i for i in data.subset("train") if data.labels(i)]
    random.Random(1729).shuffle(ids)
    if len(ids) < 64:
        raise ValueError("too few positive training inputs")
    out.mkdir()
    for name in ("nano", "tiny"):
        torch.cuda.reset_peak_memory_stats()
        net = detector(root, name).cuda()
        opt = optimizer(net)
        start = time.perf_counter()
        steps = []
        for k in range(0, 64, 4):
            steps.append(update(net, opt, *batch(data, ids[k : k + 4])))
        elapsed = time.perf_counter() - start
        rows = validate(net, data)
        meta = dict(
            train_positive=len(ids),
            inputs=ids[:64],
            steps=steps,
            seconds=elapsed,
            allocated=torch.cuda.max_memory_allocated(),
            dev=score(rows),
        )
        print(name, elapsed, meta["allocated"], meta["dev"], flush=True)
        (out / (name + ".json")).write_text(
            json.dumps(dict(meta=meta, rows=rows), allow_nan=False)
        )
        del opt, net


if __name__ == "__main__":
    trial(sys.argv[1], Path(sys.argv[2]))
