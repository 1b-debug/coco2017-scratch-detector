"""Audit the unaugmented VOC subset before model selection. No files extracted."""

import argparse
import hashlib
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

VOC_SHA = "3d5a25726f045f230eccbabfc9e3ef4db3916464dcda4d7f48102e7a9ababd20"


def group(name):
    stem = Path(name).name
    return stem.split("_MOV-")[0] if "_MOV-" in stem else stem[:11]


def selected(z):
    return sorted(
        n
        for n in z.namelist()
        if n.startswith(("valid/", "test/")) and n.endswith(".jpg")
    )


def audit(path):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != VOC_SHA:
            raise ValueError("Expected Indoor Objects v2 VOC archive")
    counts = defaultdict(Counter)
    fingerprints = []
    with zipfile.ZipFile(path) as z:
        names = selected(z)
        if len({Path(n).name.split(".rf.")[0] for n in names}) != len(names):
            raise ValueError("repeated source")
        for n in names:
            g = group(n)
            counts[g]["frames"] += 1
            annotation = ET.fromstring(z.read(n[:-3] + "xml"))
            counts[g].update(o.text for o in annotation.findall("object/name"))
            image = cv2.imdecode(
                np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_GRAYSCALE
            )
            if image.shape != (640, 640):
                raise ValueError(n)
            small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
            low = cv2.dct(small.astype(np.float32))[:8, :8].flatten()[1:]
            fingerprints.append(
                (
                    g,
                    int.from_bytes(np.packbits(low > np.median(low)), "big"),
                    small.astype(np.float32).flatten(),
                )
            )
    pairs = Counter()
    for i, (g, h, x) in enumerate(fingerprints):
        for k, j, y in fingerprints[:i]:
            if g != k and ((h ^ j).bit_count() <= 8 or np.mean(np.abs(x - y)) <= 12):
                pairs[tuple(sorted((g, k)))] += 1
    for g, c in sorted(counts.items()):
        print(g, c["frames"], c["human"], c["chair"])
    print("labels", sum(counts.values(), Counter()))
    print("potential cross-group matches", pairs)
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("voc")
    audit(parser.parse_args().voc)
