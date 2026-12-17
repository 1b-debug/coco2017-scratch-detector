from pathlib import Path

import pytest
from paired_plot import render
from predict_one import predict
from replay_public import HERE, replay
from summarize_paired import read


def test_public_table_and_endpoints():
    out = HERE / "results/paired"
    report = read(out / "receipts.json")
    assert render(report["evaluation"]["receipts"]) == (out / "small.svg").read_text(
        encoding="utf8"
    )
    assert replay(report) == (out / "tables.md").read_text(encoding="utf8")
    assert not report["evaluation"]["primary_pass"]
    report["evaluation"]["receipts"]["tiny-12000-s17"]["weights"] = "wrong"
    with pytest.raises(ValueError, match="endpoint"):
        replay(report)


def test_predict_input_validation():
    with pytest.raises(FileNotFoundError, match="paired"):
        predict(Path("missing"), Path("missing"), 0.2)
    with pytest.raises(ValueError, match="threshold"):
        predict(Path("missing"), Path("missing"), -1)
