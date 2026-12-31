"""Split on source sequence or capture date before reading model inputs."""

import hashlib
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from .audit import group, selected, VOC_SHA

TRAIN = {"IMG_3041", "IMG_3042", "IMG_3043", "IMG_3045"}
DEV = {
    "IMG_5996",
    "IMG_5998",
    *("IMG202503" + d for d in ("11", "14", "16", "17", "20")),
}
LABELS = {"human": 1, "chair": 62}


def partition(g):
    if g in TRAIN or g.startswith("IMG2023"):
        return "train"
    return "dev" if g in DEV else "test"


def objects(xml):
    result = []
    for obj in ET.fromstring(xml).findall("object"):
        cat = LABELS.get(obj.findtext("name"))
        if cat is None:
            continue
        if obj.findtext("difficult", "0") != "0":
            raise ValueError("unexpected difficult tag")
        box = obj.find("bndbox")
        # VOC export uses 1..641 edges on a 640 pixel canvas.
        x, y, r, b = [
            float(box.findtext(key)) - 1 for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        if not 0 <= x < r <= 640 or not 0 <= y < b <= 640:
            raise ValueError((x, y, r, b))
        result.append([cat, x, y, r - x, b - y])
    return result


class Indoor:
    def __init__(self, root):
        path = Path(root) / "voc.zip"
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != VOC_SHA:
                raise ValueError("incorrect data digest")
        self.z = zipfile.ZipFile(path)
        self.names = selected(self.z)

    def subset(self, split):
        return [i for i, n in enumerate(self.names) if partition(group(n)) == split]

    def image(self, i):
        return cv2.imdecode(
            np.frombuffer(self.z.read(self.names[i]), np.uint8), cv2.IMREAD_COLOR
        )

    def labels(self, i):
        return objects(self.z.read(self.names[i][:-3] + "xml"))

    def unit(self, i):
        return group(self.names[i])
