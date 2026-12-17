"""Replay paired detector statistics from aggregate receipts, without datasets."""

import argparse
import json
from pathlib import Path
from kitti_transfer.score import summarize
from summarize_paired import aggregate, markdown, read, require

HERE = Path(__file__).resolve().parent
SEEDS = [17, 29, 43]


def compact(full: dict, transfer: dict) -> dict:
    require(not full["missing"], "missing receipts")
    for split in ("development", "evaluation"):
        full[split] = {"receipts": full[split]["receipts"]}
    for directions in full["cases"].values():
        for row in directions.values():
            case = row["first"]
            if case:
                case["truth"] = {k: case["truth"][k] for k in ("id", "image_id")}
                case["prediction"] = {"score": case["prediction"]["score"]}
    for row in transfer["results"]:
        row.pop("file")
    full["transfer"] = transfer["results"]
    return full


def replay(report: dict) -> str:
    spec = read(HERE / "experiments/paired-v1.json")
    require(report["spec"] == spec, "config")
    names = [f"{model}-{n}" for model, n in spec["arms"]]
    expected = {f"{arm}-s{s}" for arm in names for s in SEEDS}
    require(set(report["training"]) == expected, "training coverage")
    for split, n in (("development", 500), ("evaluation", 4500)):
        part = report[split]
        receipts = part["receipts"]
        require(set(receipts) == expected | {"official"}, "evaluation coverage")
        for key, row in receipts.items():
            require(
                row["images"] == n
                and row["split"] == split
                and row["official"] == (key == "official"),
                "split",
            )
            if key != "official":
                require(row["weights"] == report["training"][key]["onnx"], "endpoint")
        part.update(aggregate(receipts, names, SEEDS))
    records = report["transfer"]
    models = ["official"] + [f"{name}-{s}" for s in SEEDS for name in ("tiny", "yolo")]
    seqs = ["0010", "0011", "0012", "0013", "0018", "0019", "0020"]
    require(
        len(records) == 49
        and {(r["model"], r["seq"]) for r in records}
        == {(m, s) for m in models for s in seqs},
        "KITTI coverage",
    )
    summary = summarize(records, SEEDS)
    rows = [
        "## KITTI · sequence macro AP / 序列宏平均",
        "",
        "|Model|Car50|Car75|Pedestrian50|Pedestrian75|",
        "|---|---:|---:|---:|---:|",
    ]
    for model in models:
        rows.append(
            "|"
            + model
            + "|"
            + "|".join(f"{r['macro'][model]:.3f}" for r in summary.values())
            + "|"
        )
    rows.extend(
        [
            "",
            "TinyDet − YOLO11n · 95% geographic group bootstrap / 地理组重采样",
            "",
            "|Endpoint|17|29|43|Mean|95%|Discarded|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for key, r in summary.items():
        vals = "|".join(f"{v:.3f}" for v in [*r["deltas"], r["mean"]])
        rows.append(
            f"|{key}|{vals}|[{r['interval'][0]:.3f}, {r['interval'][1]:.3f}]|{r['discarded']}|"
        )
    rows.extend(
        [
            "",
            "### Per sequence / 逐序列",
            "",
            "|Model|Seq|Car50|Car75|Pedestrian50|Pedestrian75|",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for record in records:
        cells = []
        for key in ("Car", "Pedestrian"):
            for t in ("50", "75"):
                row = record["scores"][key][t]
                cells.append(
                    f"{row['ap']:.3f}"
                    if row["ap"] is not None
                    else f"— ({row['fp']} FP)"
                )
        rows.append(f"|{record['model']}|{record['seq']}|" + "|".join(cells) + "|")
    return markdown(report) + "\n" + "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--details",
        type=Path,
        help="export all per-seed differences and intervals to a new file",
    )
    parser.add_argument(
        "--pack", type=Path, nargs=3, metavar=("FULL", "TRANSFER", "OUT")
    )
    args = parser.parse_args()
    if args.pack:
        a, b, out = args.pack
        out.mkdir()
        record = compact(read(a), read(b))
        (out / "receipts.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        (out / "tables.md").write_text(replay(record), encoding="utf8")
    else:
        out = HERE / "results/paired"
        record = read(out / "receipts.json")
        table = replay(record)
        require(
            table == (out / "tables.md").read_text(encoding="utf8"), "table changed"
        )
        print(
            "Verified 18 training runs, 38 COCO receipts and 49 KITTI sequence summaries."
        )
    if args.details:
        with args.details.open("x", encoding="utf8") as f:
            json.dump(
                {k: record[k]["paired"] for k in ("development", "evaluation")},
                f,
                indent=2,
                allow_nan=False,
            )
