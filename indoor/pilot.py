import json
import sys
import time
from pathlib import Path

import torch

from .data import Indoor
from .engine import prepare, decode
from .models import detector
from .score import score


@torch.no_grad()
def validate(net, data):
    net.eval()
    rows = []
    for i in data.subset("dev"):
        im = data.image(i)
        raw = net(torch.from_numpy(prepare(im)).cuda()).cpu().numpy()
        rows.append(
            dict(id=i, unit=data.unit(i), gt=data.labels(i), pred=decode(raw, im.shape))
        )
    return rows


def configure():
    torch.manual_seed(1729)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main(root, out):
    configure()
    data = Indoor(root)
    out.mkdir()
    for name in ("nano", "tiny"):
        net = detector(root, name).cuda()
        t = time.perf_counter()
        rows = validate(net, data)
        print(name, len(rows), score(rows), time.perf_counter() - t, flush=True)
        (out / (name + ".json")).write_text(json.dumps(rows, allow_nan=False))
        del net


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
