"""Load the pinned upstream architecture and two non-pickle COCO checkpoints."""

import hashlib
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

REVISION = "6ddff4824372906469a7fae2dc3206c7aa4bbaee"
DIGEST = {
    "yolox2.zip": "647bba7d16cc7e13feb5f2beca0296f86186c944f5a8fa9ccefc2629758bccba",
    "nano.safetensors": "9aaddd214097b9dd04ffff97e7ffdbcb5a6965c9c6a12308593b33979e2eb112",
    "tiny.safetensors": "103b9564f45db23e3f1f88e36a24733b20bc4f1cc011b94771407b640a52cfc7",
}


def checked(root, name):
    p = Path(root).resolve() / name
    if hashlib.sha256(p.read_bytes()).hexdigest() != DIGEST[name]:
        raise ValueError(f"digest mismatch: {name}")
    return p


def detector(root, variant):
    upstream = str(checked(root, "yolox2.zip") / ("YOLOX-" + REVISION))
    if upstream not in sys.path:
        sys.path.insert(0, upstream)
    from yolox.models import YOLOPAFPN, YOLOXHead, YOLOX

    if not sys.modules["yolox"].__file__.startswith(upstream):
        raise ImportError("unexpected YOLOX on path")
    width = {"nano": 0.25, "tiny": 0.375}[variant]
    depthwise = variant == "nano"
    model = YOLOX(
        YOLOPAFPN(0.33, width, depthwise=depthwise),
        YOLOXHead(80, width, depthwise=depthwise),
    )
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.eps = 1e-3
            layer.momentum = 0.03
    model.load_state_dict(
        load_file(str(checked(root, variant + ".safetensors"))), strict=True
    )
    model.head.decode_in_inference = False
    return model.eval()


if __name__ == "__main__":
    for name in ("nano", "tiny"):
        net = detector(sys.argv[1], name)
        print(name, sum(p.numel() for p in net.parameters()))
        with torch.no_grad():
            y = net(torch.zeros(1, 3, 416, 416))
            print(y.shape, y.isfinite().all().item())
