"""Summarize a local run without exposing image identifiers or box coordinates."""
import argparse
import json
from pathlib import Path

from .metrics import diagnostics, timings
from .score import score


def report(path):
    n = {"indoor": 331, "general": 857, "speed": 100}[path.stem]
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != n or len({r["id"] for r in rows}) != n:
        raise ValueError("incomplete or duplicate input")
    result = dict(ap=score(rows), rates=diagnostics(rows))
    if path.stem == "speed":
        result["latency"] = timings(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    print(json.dumps(report(parser.parse_args().path), indent=2, allow_nan=False))
