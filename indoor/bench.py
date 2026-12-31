"""Synchronous batch-one image-to-box measurement primitives."""

from time import perf_counter_ns

import numpy as np
import torch

from .engine import prepare, decode


class Torch:
    def __init__(self, net, device, bits):
        self.device = device
        self.dtype = {16: torch.float16, 32: torch.float32}[bits]
        self.net = net.to(device=device, dtype=self.dtype).eval()

    @torch.no_grad()
    def __call__(self, x):
        y = self.net(torch.from_numpy(x).to(device=self.device, dtype=self.dtype))
        if self.device == "cuda":
            torch.cuda.synchronize()
        return y.cpu().float().numpy()


def measure(image, runner):
    # Start from a decoded in-memory BGR frame. Output is host boxes.
    t0 = perf_counter_ns()
    x = prepare(image)
    t1 = perf_counter_ns()
    raw = runner(x)
    t2 = perf_counter_ns()
    pred = decode(raw, image.shape)
    t3 = perf_counter_ns()
    ms = dict(
        pre=(t1 - t0) / 1e6,
        infer=(t2 - t1) / 1e6,
        post=(t3 - t2) / 1e6,
        total=(t3 - t0) / 1e6,
    )
    if not np.isclose(ms["total"], ms["pre"] + ms["infer"] + ms["post"]):
        raise ArithmeticError(ms)
    return dict(ms=ms, pred=pred)
