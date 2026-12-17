"""Materialize a read-only RGB training pool for paired detector runs."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample(path: Path, size: int) -> tuple:
    labels = path.parents[2] / "labels" / path.parent.name / (path.stem + ".txt")
    image_bytes = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"undecodable image {path.name}")
    h, w = image.shape[:2]
    scale = size / max(h, w)
    width, height = round(w * scale), round(h * scale)
    x, y = (size - width) // 2, (size - height) // 2
    result = np.full((size, size, 3), 114, dtype=np.uint8)
    result[y : y + height, x : x + width] = cv2.resize(image, (width, height))[
        :, :, ::-1
    ]
    label_bytes = labels.read_bytes()
    rows = np.array(
        [line.split() for line in label_bytes.splitlines() if line.strip()],
        dtype=np.float32,
    ).reshape(-1, 5)
    center = rows[:, 1:3] * [width, height] + [x, y]
    half = rows[:, 3:5] * [width, height] / 2
    rows[:, 1:3] = np.clip(center - half, 0, size)
    rows[:, 3:5] = np.clip(center + half, 0, size)
    if not np.isfinite(rows).all() or (rows[:, 3:5] <= rows[:, 1:3]).any():
        raise ValueError(f"degenerate label {path.name}")
    return result, {
        "id": int(path.stem),
        "image_sha": hashlib.sha256(image_bytes).hexdigest(),
        "labels_sha": hashlib.sha256(label_bytes).hexdigest(),
        "targets": rows.tolist(),
    }


def build(data: Path, destination: Path, size: int) -> None:
    if size <= 0 or size % 32:
        raise ValueError("size must be a positive multiple of 32")
    paths = [data / x for x in (data / "train_large.txt").read_text().splitlines()]
    small = [data / x for x in (data / "train_small.txt").read_text().splitlines()]
    val_ids = {p.stem for p in (data.parent / "val2017").glob("*.jpg")}
    if (
        len(val_ids) != 5000
        or len(paths) != 12000
        or len(small) != 2400
        or paths[:2400] != small
    ):
        raise ValueError("expected nested 2400/12000 pools and 5000 validation images")
    ids = {p.stem for p in paths}
    if ids & val_ids or len(ids) != len(paths):
        raise ValueError("duplicate or validation image in training pool")
    destination.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cache = destination / "rgb.npy"
    array = np.lib.format.open_memmap(
        cache, mode="w+", shape=(len(paths), size, size, 3), dtype=np.uint8
    )
    records = []
    with ThreadPoolExecutor(5) as pool:
        for start in range(0, len(paths), 100):
            for index, (image, row) in enumerate(
                pool.map(lambda p: sample(p, size), paths[start : start + 100]), start
            ):
                array[index] = image
                records.append(row)
            if start % 1000 == 0:
                print(start, len(records), flush=True)
    array.flush()
    del array
    manifest = {
        "size": size,
        "small": len(small),
        "rgb_sha": digest(cache),
        "records": records,
        "source": digest(Path(__file__)),
        "validation_ids": sorted(map(int, val_ids)),
    }
    tmp = destination / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf8")
    os.replace(tmp, destination / "manifest.json")
    print("pool ready", len(records), manifest["rgb_sha"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args()
    build(args.data, args.destination, args.size)
