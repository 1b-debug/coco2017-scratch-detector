"""Known answers independent of image data and model weights."""

import pytest

from .score import labels, score, summarize

BOX = [0, 0, 40, 40]


def det(x=0, confidence=0.5, cat="Car"):
    return [x, 0, x + 40, 40, confidence, cat]


def test_duplicate_empty_and_recall_grid():
    gt = [[("Car", True, BOX), ("Car", True, [80, 0, 120, 40])]]
    r = score(gt, [[det(), det()]], "Car")
    assert r["50"]["tp"] == r["50"]["fp"] == r["50"]["fn"] == 1
    assert r["50"]["ap"] == pytest.approx(100 * 51 / 101)
    assert score([[]], [[det()]], "Car")["50"] == {
        "ap": None,
        "tp": 0,
        "fp": 1,
        "fn": 0,
        "ignored": 0,
    }
    assert score(gt, [[]], "Car")["50"]["ap"] == 0


def test_order_and_assignment():
    gt = [[("Car", True, BOX)]]
    assert score(gt, [[det(99), det()]], "Car")["50"]["ap"] == 50
    assert score(gt, [[det(99), det(0, 0.95)]], "Car")["50"]["ap"] == 100
    pred = [[0, 0, 20, 40, 0.4, "Car"]]
    r = score(gt, [pred], "Car")
    assert r["50"]["ap"] == 100 and r["75"]["ap"] == 0


def test_neutral_and_bad_boxes(tmp_path):
    p = tmp_path / "labels.txt"
    p.write_text("0 4 Car 1 0 -1 0 0 40 40\n0 5 Car 0 0 -1 80 0 120 25\n")
    gt = labels(p, 1)
    assert not any(entry[1] for entry in gt[0])
    gt[0].extend(
        [("Van", True, [160, 0, 200, 40]), ("DontCare", False, [240, 0, 280, 40])]
    )
    r = score(
        gt, [[det(), det(160), det(240), det(260), [0, 0, 0, 15, 0.3, "Car"]]], "Car"
    )
    assert r["invalid"] == 1 and r["50"]["ignored"] == 3 and r["50"]["fp"] == 1
    with pytest.raises(ValueError):
        score(gt, [[det(0, float("nan"))]], "Car")
    assert (
        score([[("Cyclist", True, BOX)]], [[det(cat="Pedestrian")]], "Pedestrian")[
            "50"
        ]["ignored"]
        == 1
    )


def test_macro_weight_and_discarded_draws():
    records = []
    for name in ("official", "tiny-17", "yolo-17"):
        for i, g in enumerate([0, 0, 1, 2]):
            v = [15.0, 15.0, 0.0, None][i]
            if v is not None and name != "tiny-17":
                v = 0.0
            scores = {
                c: {k: {"ap": v if c == "Car" else None} for k in ("50", "75")}
                for c in ("Car", "Pedestrian")
            }
            records.append({"model": name, "seq": str(i), "group": g, "scores": scores})
    report = summarize(records, [17])
    assert report["Car50"]["mean"] == 10.0
    assert report["Car50"]["empty"] == ["3"]
    assert 250 < report["Car50"]["discarded"] < 500
    assert report["Pedestrian50"]["discarded"] == 10000
    with pytest.raises(ValueError):
        summarize(records[:-1], [17])
