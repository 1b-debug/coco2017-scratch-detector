"""Negative and analytic checks for the public replay."""
from pathlib import Path
import json
import pytest
from .verify import load, equal
from .checks import selection, resources, compare
from .ranks import summary

ROOT = Path(__file__).resolve().parents[1] / "results" / "indoor"


def test_ignore_then_false_then_hit():
    part = {"gt": [1], "ranks": [[0, 0, 1023], [0, 0, 0], [0, 1023, 0]]}
    empty = {"gt": [0], "ranks": []}
    result = summary({"all": [part, empty], "small": [empty, empty]})
    assert result["ap"] == pytest.approx(50)
    assert result["chair"] is None and result["small"] is None


def test_wrong_epoch():
    records = json.loads((ROOT / "training.json").read_bytes())
    records["tiny-1701"]["chosen"] = 3
    with pytest.raises(ValueError, match="checkpoint"):
        selection(records, set(records))


def test_missing_sample():
    series = load(ROOT, "telemetry.json.gz")
    series["mem-nano-trt-32"]["memory"].pop()
    report = json.loads((ROOT / "resources.json").read_bytes())
    with pytest.raises(ValueError, match="sampling"):
        resources(series, report, set(series), equal)


def test_incomplete_pairs():
    rows = load(ROOT, "paired-errors.json.gz")["tiny-trt-32"]
    rows[2][0] += 1
    with pytest.raises(ValueError, match="frame count"):
        compare(rows, 32)


def test_no_broadcast():
    with pytest.raises(ValueError):
        equal([1, 1, 1], 1)
