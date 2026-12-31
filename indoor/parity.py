"""Probe raw discrepancies and post-NMS matched boxes on development images."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torchvision.ops import box_iou

from .data import Indoor
from .engine import prepare, decode
from .models import detector


def matches(a, b, threshold=0.25):
    a, b = [[r for r in rows if r[1] >= threshold] for rows in (a, b)]
    errors, used = [], set()
    if a and b:

        def xy(rows):
            t = torch.tensor([r[2:] for r in rows], dtype=torch.float32)
            t[:, 2:] += t[:, :2]
            return t

        x, y = xy(a), xy(b)
        overlap = box_iou(x, y).numpy()
        for i, row in enumerate(a):
            for j in np.argsort(-overlap[i], kind="stable"):
                if j not in used and b[j][0] == row[0] and overlap[i, j] >= 0.5:
                    used.add(j)
                    errors.append(
                        [
                            float(overlap[i, j]),
                            float((x[i] - y[j]).abs().max()),
                            abs(row[1] - b[j][1]),
                        ]
                    )
                    break
    return dict(
        ref=len(a), extra=len(b) - len(used), missed=len(a) - len(used), matches=errors
    )


def compare(ref, pred, shape):
    delta = np.abs(ref - pred)
    return dict(
        max_raw=float(delta.max()),
        mean_raw=float(delta.mean()),
        max_score_delta=float(delta[:, :, 4:].max()),
        boxes=matches(decode(ref, shape), decode(pred, shape)),
    )


class Ort:
    def __init__(self, path, cuda, profile=None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if profile:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile)
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(ort.get_available_providers())
        providers = [(provider, {"use_tf32": "0"})] if cuda else [provider]
        self.session = ort.InferenceSession(str(path), options, providers=providers)
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(self.session.get_providers())
        self.dtype = (
            np.float16
            if self.session.get_inputs()[0].type == "tensor(float16)"
            else np.float32
        )

    def __call__(self, x):
        return self.session.run(["dense"], {"image": x.astype(self.dtype, copy=False)})[
            0
        ].astype(np.float32, copy=False)

    def providers(self):
        path = self.session.end_profiling()
        events = json.loads(Path(path).read_text(encoding="utf8"))
        return Counter(
            e["args"]["provider"] for e in events if e.get("args", {}).get("provider")
        )


def probe(root, graphs, out, backend):
    from .pilot import configure

    configure()
    data = Indoor(root)
    out.mkdir()
    subset = [
        i
        for i in data.subset("dev")
        if data.unit(i) in {"IMG_5996", "IMG_5998", "IMG20250311"}
    ][::20]
    subset += [i for i in data.subset("dev") if data.labels(i) and i not in subset][::3]
    for name in ("nano", "tiny"):
        ref = detector(root, name)
        with torch.no_grad():
            samples = []
            for i in subset:
                image = data.image(i)
                x = prepare(image)
                samples.append((i, x, ref(torch.from_numpy(x)).numpy(), image.shape))
        for bits in (32, 16):
            key = name + str(bits)
            if backend == "trt":
                from .trt import Engine

                runner = Engine(graphs / (key + ".plan"))
            elif backend.startswith("torch-"):
                from .bench import Torch

                runner = Torch(detector(root, name), backend.split("-")[1], bits)
            else:
                runner = Ort(graphs / (key + ".onnx"), backend == "cuda", out / key)
            rows = [
                dict(id=i, **compare(y, runner(x), shape)) for i, x, y, shape in samples
            ]
            dispatch = (
                {"torch": backend}
                if backend.startswith("torch-")
                else runner.providers()
            )
            print(
                key,
                dispatch,
                len(rows),
                max(r["max_raw"] for r in rows),
                [sum(r["boxes"][k] for r in rows) for k in ("ref", "missed", "extra")],
                flush=True,
            )
            (out / (key + ".json")).write_text(
                json.dumps(dict(rows=rows, dispatch=dispatch), allow_nan=False)
            )
            del runner


if __name__ == "__main__":
    probe(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
