"""Compute train2017 eligible pool size and memory costs without decoding images."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile


def stream(z: ZipFile, field: str):
    # The original COCO training JSON is a single long line. Only retain one chunk.
    key = '"' + field + '": ['
    decoder = json.JSONDecoder()
    with z.open("annotations/instances_train2017.json") as source:
        buf = ""
        while key not in buf:
            chunk = source.read(1048576)
            if not chunk:
                raise ValueError(field)
            buf = buf[-len(key) :] + chunk.decode("latin1")
        buf = buf.split(key, 1)[1]
        idx = 0
        while True:
            if len(buf) - idx < 65536:
                buf = buf[idx:] + source.read(1048576).decode("latin1")
                idx = 0
            while buf[idx] in " ,\n\t\r":
                idx += 1
            if buf[idx] == "]":
                break
            try:
                item, idx = decoder.raw_decode(buf, idx)
            except json.JSONDecodeError:
                chunk = source.read(1048576)
                if not chunk:
                    raise
                buf = buf[idx:] + chunk.decode("latin1")
                idx = 0
                continue
            yield item


def count(path: Path):
    with ZipFile(path) as z:
        images = {r["id"]: (r["width"], r["height"]) for r in stream(z, "images")}
        ids = set()
        for r in stream(z, "annotations"):
            if r["iscrowd"] or r["category_id"] not in {1, 2, 3, 4, 6, 8}:
                continue
            w, h = images[r["image_id"]]
            x, y, dx, dy = r["bbox"]
            if min(x + dx, w) > max(0, x) and min(y + dy, h) > max(0, y):
                ids.add(r["image_id"])
    return len(ids), len(images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    for n in (2400, 10000, 12000, 30000, *count(args.annotations)):
        print(n, round(384 * 384 * 3 * n / 2**30, 3), min(n, 48000), (n * 4 + 15) // 16)
