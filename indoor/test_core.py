"""CPU-only checks. No external weights, network access or training."""

import numpy as np
import pytest

from .data import objects, partition
from .engine import decode, prepare, GRID, STRIDE
from .parity import matches
from .score import score
from .metrics import counts, rates, timings


def test_score():
    row = dict(gt=[[1, 0, 0, 10, 10]], pred=[[1, 0.99, 0, 0, 10, 10]])
    assert score([row])["ap"] == pytest.approx(100)
    assert score([row])["chair"] is None
    row["pred"] = []
    assert score([row])["ap"] == 0
    row["gt"] = []
    assert score([row])["ap"] is None


def test_class_separation():
    row = dict(gt=[[62, 0, 0, 12, 12]], pred=[[1, 0.99, 0, 0, 12, 12]])
    assert score([row])["ap"] == 0


def test_decode():
    p = np.zeros((1, len(GRID), 85), np.float32)
    p[0, 53, 4:6] = [0.8, 0.5]
    p[0, 53, 61] = 0.75
    p[0, 54, 0] = -1
    p[0, 54, 4:6] = [0.7, 0.5]
    result = decode(p, (832, 832))
    assert len(result) == 2
    assert result[0] == pytest.approx([62, 0.6, 8, 8, 16, 16])
    assert result[1] == pytest.approx([1, 0.4, 8, 8, 16, 16])
    assert STRIDE[-1].item() == 32
    p[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        decode(p, (640, 640))


def test_padding():
    bgr = np.full((10, 20, 3), [20, 30, 40], np.uint8)
    x = prepare(bgr)
    assert x[0, :, 207, 102].tolist() == [20, 30, 40]
    assert x[0, :, 208, 102].tolist() == [114] * 3


def test_split():
    assert partition("IMG_3041") == "train"
    assert partition("IMG_5998") == "dev"
    assert partition("IMG_6033") == "test"


def test_edges():
    xml = """<annotation><object><name>human</name><bndbox>
    <xmin>1</xmin><xmax>641</xmax><ymin>4</ymin><ymax>24</ymax>
    </bndbox></object></annotation>"""
    assert objects(xml) == [[1, 0.0, 3.0, 640.0, 20.0]]
    with pytest.raises(ValueError):
        objects(xml.replace("641", "642"))


def test_matching():
    row = [62, 0.25, 0, 0, 10, 10]
    result = matches([row, row], [row])
    assert result["missed"] == 1
    assert result["extra"] == 0
    assert result["matches"] == [[1.0, 0.0, 0.0]]


def test_count_crowd_and_duplicates():
    pred = [1, 0.5, 0.0, 0.0, 5.0, 5.0]
    row = {
        "gt": [[1, 0, 0, 5, 5], [1, 30, 30, 10, 10, 100, 1]],
        "pred": [pred, pred, [1, 0.7, 32, 32, 2, 2]],
    }
    assert counts(row, 1).tolist() == [1, 1, 0]
    assert rates(counts(row, 62))["recall"] is None
    assert rates(counts(row, 1))["precision"] == 0.5


def test_throughput_uses_total_time():
    rows = [{"ms": dict(pre=1, post=1, infer=v - 2, total=v)} for v in (4, 4, 22)]
    result = timings(rows)
    assert result["fps"] == 100
    assert result["total"][0] == 4
