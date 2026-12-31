import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import onnxruntime as ort

from .audit import selected, group
from .models import detector
from .engine import prepare, decode


def run(root):
    print(
        torch.__version__,
        torch.version.cuda,
        torch.cuda.is_available(),
        ort.__version__,
        ort.get_available_providers(),
        flush=True,
    )
    with zipfile.ZipFile(Path(root) / "voc.zip") as z:
        names = [
            n
            for n in selected(z)
            if group(n) in {"IMG_5996", "IMG_5998", "IMG20250311"}
        ]
        images = [
            cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            for n in names[::20]
        ]
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        for variant in ("nano", "tiny"):
            for device in ("cpu", "cuda"):
                for dtype in (torch.float32, torch.float16):
                    model = detector(root, variant).to(device=device, dtype=dtype)
                    raw = []
                    for im in images:
                        y = model(
                            torch.from_numpy(prepare(im)).to(device=device, dtype=dtype)
                        )
                        if device == "cuda":
                            torch.cuda.synchronize()
                        raw.append(y.float().cpu().numpy())
                    if device == "cpu" and dtype == torch.float32:
                        ref = np.stack(raw)
                    counts = [
                        len(decode(y, im.shape, 0.25)) for im, y in zip(images, raw)
                    ]
                    print(
                        variant,
                        device,
                        dtype,
                        counts,
                        np.max(np.abs(ref - np.stack(raw))),
                        torch.cuda.max_memory_allocated(),
                        flush=True,
                    )
                    del model


if __name__ == "__main__":
    run(sys.argv[1])
