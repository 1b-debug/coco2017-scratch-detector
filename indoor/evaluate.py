"""Frozen paired workloads. Inputs and all unredacted predictions stay local."""

import argparse
import json
from pathlib import Path
import random
import sys

import cv2
import torch
from safetensors.torch import load_file

from .bench import measure, Torch
from .data import Indoor
from .models import detector
from .parity import Ort
from .pilot import configure


class General:
    def __init__(self, base):
        self.base = base
        annotation = json.loads(
            (base / "annotations" / "instances_val2017.json").read_bytes()
        )
        self.items = {im["id"]: [] for im in annotation["images"] if im["license"] == 4}
        if len(self.items) != 857:
            raise ValueError("unrecognized COCO input")
        for a in annotation["annotations"]:
            if a["image_id"] in self.items and a["category_id"] in (1, 62):
                self.items[a["image_id"]].append(
                    [a["category_id"], *a["bbox"], a["area"], a["iscrowd"]]
                )

    def image(self, i):
        return cv2.imread(str(self.base / "val2017" / f"{i:012d}.jpg"))

    def unit(self, i):
        return i

    def labels(self, i):
        return self.items[i]


def workload(data, task):
    if task == "general":
        return sorted(data.items)
    ids = data.subset("test")
    if task == "speed":
        return random.Random(38127).sample(ids, 100)
    if task == "indoor":
        return ids
    raise ValueError(task)


def setup(root, name, bits, mode, graphs, weight):
    if mode.startswith("torch-"):
        net = detector(root, name)
        if weight:
            net.head.cls_preds.load_state_dict(load_file(str(weight)), strict=True)
        return Torch(net, mode.split("-")[1], bits)
    if weight:
        raise ValueError("deployment study uses common COCO weights only")
    if mode == "trt":
        from .trt import Engine

        return Engine(graphs / f"{name}{bits}.plan")
    if mode in ("ort-cpu", "ort-cuda"):
        return Ort(graphs / f"{name}{bits}.onnx", mode == "ort-cuda")
    raise ValueError(mode)


def execute(a):
    configure()
    cv2.setNumThreads(1)
    indoor = Indoor(a.root)
    runner = setup(a.root, a.name, a.bits, a.mode, a.graphs, a.weight)
    out = a.out
    out.mkdir()
    warm = indoor.subset("dev")[:10]
    for i in warm:
        measure(indoor.image(i), runner)
    use_gpu = "cuda" in a.mode or a.mode == "trt"
    if use_gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for task in a.tasks:
        dataset = General(a.coco) if task == "general" else indoor
        ids = workload(dataset, task)
        rows = []
        with (out / f"{task}.jsonl").open("x") as f:
            for i in ids:
                image = dataset.image(i)
                item = measure(image, runner)
                row = dict(id=i, unit=dataset.unit(i), gt=dataset.labels(i), **item)
                print(
                    json.dumps(row, allow_nan=False, separators=(",", ":")),
                    file=f,
                    flush=True,
                )
                rows.append(i)
        if rows != ids or len(rows) != len(set(rows)):
            raise ValueError("incomplete run")
        print(task, len(rows), flush=True)
    print(
        "torch_peak", torch.cuda.max_memory_allocated() if use_gpu else None, flush=True
    )
    print("versions", torch.__version__, sys.version, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("name", choices=["nano", "tiny"])
    parser.add_argument(
        "mode", choices=["torch-cpu", "torch-cuda", "ort-cpu", "ort-cuda", "trt"]
    )
    parser.add_argument("bits", type=int, choices=[16, 32])
    parser.add_argument("tasks", nargs="+", choices=["indoor", "general", "speed"])
    parser.add_argument("--graphs", type=Path)
    parser.add_argument("--weight", type=Path)
    parser.add_argument("--coco", type=Path)
    execute(parser.parse_args())
