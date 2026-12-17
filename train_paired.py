"""Train TinyDet or YOLO11n on identical deterministic COCO image and augmentation streams."""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from tinydet import TinyDet, augment, detection_loss, export_onnx
from train_scale import learning_rate
from training_pool import digest

ROOT = Path(__file__).resolve().parent


def now() -> str:
    return datetime.now(UTC).isoformat()


def save_json(path: Path, record: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


@contextmanager
def exclusive(path: Path):
    # A process crash releases the OS lock even when the marker file remains.
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def initialize(variant: str):
    if variant == "yolo":
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import DetectionModel

        model = DetectionModel("yolo11n.yaml", nc=6, verbose=False)
        model.args = get_cfg()
        return model
    return TinyDet(
        num_classes=6,
        small=variant in ("small", "joint"),
        light=variant in ("light", "joint"),
    )


def tensor_hash(model) -> str:
    fingerprint = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        fingerprint.update(key.encode())
        fingerprint.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return fingerprint.hexdigest()


def objective(model, images, targets, variant):
    raw = model(images)
    if variant != "yolo":
        return detection_loss(raw, targets, model.strides)[0]
    rows = torch.cat(targets)
    xywh = torch.cat(((rows[:, 1:3] + rows[:, 3:]) / 2, rows[:, 3:] - rows[:, 1:3]), 1)
    indices = torch.cat([torch.full((len(row),), i) for i, row in enumerate(targets)])
    batch = {
        "img": images,
        "cls": rows[:, :1].to(images.device),
        "bboxes": (xywh / images.shape[-1]).to(images.device),
        "batch_idx": indices.to(images.device),
    }
    return model.loss(batch, raw)[0].sum() / len(images)


def augmentation_seed(seed: int, step: int) -> int:
    # CPU generators can ignore the upper 32 bits of manual_seed.
    return int(np.random.SeedSequence([seed, step, 117]).generate_state(1)[0])


def batch_at(rgb, records, draws, seed, step):
    images = []
    labels = []
    generator = torch.Generator().manual_seed(augmentation_seed(seed, step))
    for idx in draws:
        image = torch.from_numpy(rgb[idx].copy()).permute(2, 0, 1).float() / 255
        boxes = torch.tensor(records[idx]["targets"], dtype=torch.float32).reshape(
            -1, 5
        )
        image, boxes = augment(image, boxes, generator)
        images.append(image)
        labels.append(boxes)
    return torch.stack(images), labels


def checkpoint(out, model, optimizer, step, key):
    state = {
        "key": key,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "cpu": torch.get_rng_state(),
        "gpu": torch.cuda.get_rng_state(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "scheduler": {"position": step},
        "scaler": None,
        "stream_position": step,
    }
    path = out / f"step-{step:06}.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    restored = torch.load(tmp, map_location="cpu", weights_only=False)
    if restored["step"] != step or restored["key"] != key:
        raise ValueError("checkpoint readback failed")
    tmp.replace(path)
    pointer = out / "last.json"
    old = out / "previous.json"
    stale = json.loads(old.read_bytes()) if old.exists() else None
    if pointer.exists():
        save_json(old, json.loads(pointer.read_bytes()))
    save_json(pointer, {"path": path.name, "step": step, "sha": digest(path)})
    if (
        stale
        and stale["step"] < step
        and stale["path"] == f"step-{stale['step']:06}.pt"
    ):
        # Only rotate regenerable checkpoints created inside this run.
        (out / stale["path"]).unlink(missing_ok=True)


def train(args, out):
    spec = json.loads(args.config.read_bytes())
    seed = args.seed
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest = args.pool / "manifest.json"
    pool = json.loads(manifest.read_bytes())
    if pool["size"] != spec["size"] or digest(args.pool / "rgb.npy") != pool["rgb_sha"]:
        raise ValueError("pool digest or image size mismatch")
    rgb = np.load(args.pool / "rgb.npy", mmap_mode="r")
    n = args.count
    if n > len(rgb) or n > len(pool["records"]):
        raise ValueError("insufficient images")
    steps, batch = spec["steps"], spec["batch"]
    rng = np.random.default_rng(seed)
    draws = np.concatenate(
        [rng.permutation(n) for _ in range((steps * batch + n - 1) // n)]
    )[: steps * batch].reshape(steps, batch)
    model = initialize(args.variant)
    initial = tensor_hash(model)
    source = [
        Path(__file__),
        ROOT / "training_pool.py",
        ROOT / "train_scale.py",
        *sorted((ROOT / "tinydet").glob("*.py")),
    ]
    recipe = {
        "variant": args.variant,
        "seed": seed,
        "count": n,
        "config": spec,
        "initial": initial,
        "manifest": digest(manifest),
        "params": sum(p.numel() for p in model.parameters()),
        "files": {p.name: digest(p) for p in source},
        "draws": hashlib.sha256(draws.tobytes()).hexdigest(),
        "pytorch": str(torch.__version__),
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(),
    }
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    if not args.resume:
        np.save(out / "draws.npy", draws)
        save_json(
            out / "manifest.json",
            dict(
                recipe,
                run_id=out.name,
                key=key,
                started=now(),
                commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
                ).strip(),
                dirty=subprocess.check_output(
                    ["git", "status", "--short"], cwd=ROOT, text=True
                ).splitlines(),
            ),
        )
    elif json.loads((out / "manifest.json").read_bytes())[
        "key"
    ] != key or not np.array_equal(np.load(out / "draws.npy"), draws):
        raise ValueError("incompatible run, input data, code or environment")
    model = model.cuda().train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=spec["lr"], weight_decay=spec["decay"]
    )
    start = 0
    if args.resume:
        pointer = json.loads((out / "last.json").read_bytes())
        path = out / pointer["path"]
        if digest(path) != pointer["sha"]:
            raise ValueError("corrupt checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["key"] != key or state["step"] != pointer["step"]:
            raise ValueError("resume state mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        start = state["step"]
        del state
    log = out / f"attempt-{time.time_ns()}.jsonl"
    with log.open("x") as stream:
        print(
            json.dumps(
                {
                    "start": start,
                    "time": now(),
                    "parent": pointer if args.resume else None,
                }
            ),
            file=stream,
            flush=True,
        )
        for i in range(start, steps):
            tic = time.perf_counter()
            step = i + 1
            images, targets = batch_at(rgb, pool["records"], draws[i], seed, step)
            lr = learning_rate(
                step, steps, spec["warmup"], spec["lr"], spec["final_fraction"]
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, images.cuda(), targets, args.variant)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10.0, error_if_nonfinite=True
            )
            optimizer.step()
            torch.cuda.synchronize()
            row = {
                "step": step,
                "lr": lr,
                "loss": loss.item(),
                "grad": norm.item(),
                "seconds": time.perf_counter() - tic,
                "peak": torch.cuda.max_memory_allocated(),
                "sample": int(draws[i, 0]),
                "augmentation_seed": augmentation_seed(seed, step),
            }
            if step == start + 1 or step % spec["save"] in (0, 1) or step == steps:
                row["batch_sha"] = hashlib.sha256(images.numpy().tobytes()).hexdigest()
                print(row, flush=True)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if step % spec["save"] == 0 or step in (steps, args.stop):
                checkpoint(out, model, optimizer, step, key)
            if step == args.stop:
                print("Planned interruption", step, flush=True)
                return
    final = tensor_hash(model)
    if final == initial:
        raise ValueError("model parameters unchanged")
    model.eval().cpu()
    path = out / "final.onnx"
    if args.variant == "yolo":
        from ultralytics.nn.modules import Detect

        for module in model.modules():
            if isinstance(module, Detect):
                module.export = True
                module.format = "onnx"
        torch.onnx.export(
            model,
            torch.zeros(1, 3, spec["size"], spec["size"]),
            str(path),
            input_names=["images"],
            output_names=["predictions"],
            opset_version=17,
            dynamo=False,
        )
    else:
        export_onnx(model, path, spec["size"])
    save_json(
        out / "result.json",
        {
            "final": final,
            "onnx": digest(path),
            "steps": steps,
            "ended": now(),
            "peak": torch.cuda.max_memory_allocated(),
            "unique": len(np.unique(draws)),
            "draws": draws.size,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pool", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--variant", choices=["tiny", "small", "light", "joint", "yolo"], required=True
    )
    parser.add_argument("--count", type=int, choices=[2400, 12000], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    with exclusive(args.output / "run.lock"):
        if (args.output / "result.json").exists():
            raise ValueError("run already complete")
        train(args, args.output)


if __name__ == "__main__":
    main()
