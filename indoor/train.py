"""Deterministic epoch-boundary recovery, local checkpoints only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random

import torch
from safetensors.torch import save_file

from .adapt import batch, optimizer, update
from .data import Indoor
from .models import detector
from .pilot import configure, validate
from .score import score


def epoch_ids(data, seed, epoch):
    ids = [i for i in data.subset("train") if data.labels(i)]
    random.Random(seed + 1009 * epoch).shuffle(ids)
    return ids


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def fit(root, folder, config, interrupt=None):
    configure()
    data = Indoor(root)
    model = detector(root, config["name"]).cuda()
    opt = optimizer(model)
    folder.mkdir(parents=True, exist_ok=True)
    ckpt = folder / "progress.pt"
    history = []
    best, stale, chosen = -1, 0, 0
    if ckpt.exists():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if state["signature"] != fingerprint(config):
            raise ValueError("checkpoint configuration mismatch")
        history, best, stale, chosen = (
            state[k] for k in ("history", "best", "stale", "chosen")
        )
        model.head.cls_preds.load_state_dict(state["layers"])
        opt.load_state_dict(state["optimizer"])
        print("resume", len(history), flush=True)
    while len(history) < config["epochs"] and stale < config["patience"]:
        epoch = len(history) + 1
        ids = epoch_ids(data, config["seed"], epoch)
        steps = []
        for k in range(0, len(ids), 4):
            steps.append(update(model, opt, *batch(data, ids[k : k + 4])))
        rows = validate(model, data)
        metrics = score(rows)
        if metrics["ap"] > best:
            best, chosen, stale = metrics["ap"], epoch, 0
        else:
            stale += 1
        tensors = {
            k: v.detach().cpu() for k, v in model.head.cls_preds.state_dict().items()
        }
        target = folder / f"epoch{epoch}.safetensors"
        save_file(tensors, str(target))
        record = dict(
            epoch=epoch,
            ids=ids,
            steps=steps,
            dev=metrics,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        )
        history.append(record)
        print(epoch, metrics, chosen, stale, flush=True)
        tmp = ckpt.with_suffix(".tmp")
        torch.save(
            dict(
                signature=fingerprint(config),
                history=history,
                best=best,
                chosen=chosen,
                stale=stale,
                layers=tensors,
                optimizer=opt.state_dict(),
            ),
            tmp,
        )
        os.replace(tmp, ckpt)
        if interrupt == epoch:
            raise SystemExit(75)
    result = dict(
        config=config,
        history=history,
        best=best,
        chosen=chosen,
        stale=stale,
        stopped="patience" if stale >= config["patience"] else "budget",
    )
    (folder / "selection.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("folder", type=Path)
    parser.add_argument("name", choices=["nano", "tiny"])
    parser.add_argument("seed", type=int)
    parser.add_argument("epochs", type=int)
    parser.add_argument("patience", type=int)
    parser.add_argument("--interrupt", type=int)
    args = vars(parser.parse_args())
    fit(args.pop("root"), args.pop("folder"), args, args.pop("interrupt"))
