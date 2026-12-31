"""Local graphs only. The input and dense prediction tensor have fixed shapes."""

import sys
from pathlib import Path

import onnx
import torch

from .models import detector


def export(model, path, half):
    dtype = torch.float16 if half else torch.float32
    model = model.cpu().eval().to(dtype=dtype)
    x = torch.zeros(1, 3, 416, 416, dtype=dtype)
    with torch.no_grad():
        torch.onnx.export(
            model,
            x,
            str(path),
            input_names=["image"],
            output_names=["dense"],
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph, full_check=True)
    shape = [d.dim_value for d in graph.graph.output[0].type.tensor_type.shape.dim]
    if shape != [1, 3549, 85]:
        raise ValueError(shape)
    print(path.name, shape, len(graph.graph.node), path.stat().st_size, flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir()
    for name in ("nano", "tiny"):
        for precision in (32, 16):
            export(
                detector(sys.argv[1], name),
                out / f"{name}{precision}.onnx",
                precision == 16,
            )
