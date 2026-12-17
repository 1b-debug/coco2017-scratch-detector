"""Anchor-free detector. Raw channels are dx, dy, log w, log h, objectness, classes."""

import copy
import itertools
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def conv(
    cin: int, cout: int, k: int = 3, stride: int = 1, groups: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU(),
    )


def spatial(cin: int, cout: int, stride: int, light: bool) -> nn.Module:
    if light:
        return nn.Sequential(conv(cin, cin, 3, stride, cin), conv(cin, cout, 1))
    return conv(cin, cout, 3, stride)


class Residual(nn.Module):
    def __init__(self, channels: int, light: bool):
        super().__init__()
        self.layers = nn.Sequential(
            conv(channels, channels // 2, 1), spatial(channels // 2, channels, 1, light)
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.layers(x)


class Head(nn.Module):
    def __init__(self, width: int, classes: int, light: bool):
        super().__init__()
        self.box = nn.Sequential(
            spatial(width, width, 1, light), nn.Conv2d(width, 5, 1)
        )
        self.cls = nn.Sequential(
            spatial(width, width, 1, light), nn.Conv2d(width, classes, 1)
        )
        with torch.no_grad():
            self.box[-1].bias[:4].zero_()
            self.box[-1].bias[4] = math.log(0.01 / 0.99)
            self.cls[-1].bias.fill_(-2.0)

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat((self.box(x), self.cls(x)), 1)


class TinyDet(nn.Module):
    def __init__(self, num_classes: int = 6, small: bool = False, light: bool = False):
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be positive")
        self.strides = (4, 8, 16, 32) if small else (8, 16, 32)
        self.num_classes = num_classes
        self.small = small
        self.light = light
        widths = (16, 32, 64, 128, 192)
        self.stem = conv(3, widths[0], 3, 2)
        self.stages = nn.ModuleList(
            nn.Sequential(spatial(a, b, 2, light), Residual(b, light))
            for a, b in itertools.pairwise(widths)
        )
        channels = widths[-len(self.strides) :]
        width = 64
        self.lateral = nn.ModuleList(conv(c, width, 1) for c in channels)
        self.neck = nn.ModuleList(spatial(width, width, 1, light) for _ in channels)
        self.heads = nn.ModuleList(Head(width, num_classes, light) for _ in channels)

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        if not torch.jit.is_tracing() and (
            x.ndim != 4 or x.shape[1] != 3 or x.shape[2] % 32 or x.shape[3] % 32
        ):
            raise ValueError("Expected RGB BCHW with height and width divisible by 32")
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        pyramid = [
            lateral(f)
            for lateral, f in zip(self.lateral, features[-len(self.strides) :])
        ]
        for i in range(len(pyramid) - 2, -1, -1):
            pyramid[i] = pyramid[i] + F.interpolate(
                pyramid[i + 1], scale_factor=2, mode="nearest"
            )
        return tuple(
            head(block(f)) for head, block, f in zip(self.heads, self.neck, pyramid)
        )


def export_onnx(model: TinyDet, path: str | Path, size: int = 640) -> None:
    if size < 32 or size % 32:
        raise ValueError("Size must be a positive multiple of 32")
    cpu = copy.deepcopy(model).cpu().float().eval()
    torch.onnx.export(
        cpu,
        (torch.zeros(1, 3, size, size),),
        str(path),
        input_names=["images"],
        output_names=[f"stride{s}" for s in cpu.strides],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "images": {0: "batch"},
            **{f"stride{s}": {0: "batch"} for s in cpu.strides},
        },
    )
