"""Compare TinyDet CPU PyTorch heads and decoding to the ONNX CPU path."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def torch_reference(run: Path, data: Path, out: Path):
    import torch

    from tinydet import TinyDet, decode

    torch.set_num_threads(3)
    checkpoint = run / "step-003000.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != "a757194f4b8d0462dc39ccfb02c8fdf6a3901136992c038d2e9f6cdc752bc66e":
        raise ValueError("Only the audited local pilot checkpoint is supported")
    model = TinyDet(num_classes=6).eval()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    )
    out.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for i in range(12):
            image = cv2.imread(str(data / "image_02/0000" / f"{i:06}.png"))
            h, w = image.shape[:2]
            height = round(384 * h / w)
            top = (384 - height) // 2
            padded = np.full((384, 384, 3), 114, np.uint8)
            padded[top : top + height] = cv2.resize(image, (384, height))
            tensor = (
                np.ascontiguousarray(
                    padded[:, :, ::-1].transpose(2, 0, 1)[None], np.float32
                )
                / 255.0
            )
            raw = model(torch.from_numpy(tensor))
            pred = decode(raw, model.strides)[0].numpy()
            np.savez(
                out / f"{i}.npz",
                tensor=tensor,
                pred=pred,
                **{f"head{k}": x.numpy() for k, x in enumerate(raw)},
            )


def onnx_compare(run: Path, data: Path, out: Path):
    from scipy.optimize import linear_sum_assignment

    from detector import letterbox
    from prefix_inference import PairedDetector, tiny_boxes

    model = PairedDetector(run / "final.onnx")
    rows = []
    for i in range(12):
        image = cv2.imread(str(data / "image_02/0000" / f"{i:06}.png"))
        tensor = letterbox(image, 384)[0]
        with np.load(out / f"{i}.npz") as r:
            np.testing.assert_array_equal(tensor, r["tensor"])
            raw = model.session.run(None, {model.input.name: tensor})
            if len(raw) != len(r.files) - 2:
                raise ValueError("head count")
            diffs = [np.abs(x - r[f"head{k}"]) for k, x in enumerate(raw)]
            raw_ok = all(
                np.allclose(x, r[f"head{k}"], atol=2e-4, rtol=1e-4)
                for k, x in enumerate(raw)
            )
            a, b = tiny_boxes(raw, 384), r["pred"]
            diff = np.abs(a[:, None, :] - b[None, :, :])
            i1, i2 = linear_sum_assignment(
                np.max(diff[:, :, :4] / 0.02, axis=2)
                + diff[:, :, 5] * 1e6
                + diff[:, :, 4] * 1e4
            )
            paired = diff[i1, i2]
            xy, score = float(paired[:, :4].max()), float(paired[:, 4].max())
            exact = bool(np.all(paired[:, 5] == 0))
            rows.append(
                {
                    "frame": i,
                    "raw_error": float(max(x.max() for x in diffs)),
                    "raw_ok": raw_ok,
                    "onnx": len(a),
                    "torch": len(b),
                    "pixel": xy,
                    "score": score,
                    "classes": exact,
                    "reordered": int(np.sum(i1 != i2)),
                    "passed": bool(
                        raw_ok
                        and len(a) == len(b)
                        and exact
                        and xy <= 0.02
                        and score <= 1e-4
                    ),
                }
            )
    print(json.dumps(rows, indent=2))
    if not all(x["passed"] for x in rows):
        raise ValueError("decode mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["torch", "onnx"])
    for key in ["run", "data", "out"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    (torch_reference if a.mode == "torch" else onnx_compare)(a.run, a.data, a.out)
