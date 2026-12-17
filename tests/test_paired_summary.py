import json
import tempfile
import unittest
from pathlib import Path

from summarize_paired import aggregate, history, matched, primary, stats


class PairedSummaryTest(unittest.TestCase):
    def test_recovery_replaces_superseded_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = [Path(folder) / n for n in ("1", "2")]
            row = {"step": 1, "loss": 1, "lr": 0.1, "seconds": 1, "grad": 2}
            a.write_text(
                "\n".join(map(json.dumps, [{"start": 0}, row, dict(row, step=2)]))
            )
            b.write_text(
                "\n".join(
                    map(
                        json.dumps,
                        [
                            {"start": 1, "parent": {"step": 1}},
                            dict(row, step=2, loss=3),
                        ],
                    )
                )
            )
            self.assertEqual([r["loss"] for r in history([b, a])], [1, 3])
            with self.assertRaises(ValueError):
                history([b])
            b.write_text(
                json.dumps({"start": 0}) + "\n" + json.dumps(dict(row, step=2))
            )
            with self.assertRaises(ValueError):
                history([b])

    def test_primary_thresholds(self):
        good = stats([{"AP": -0.5, "AP_small": 0.5}] * 3)
        self.assertTrue(primary(good))
        bad = stats([{"AP": 1, "AP_small": x} for x in (0, 1, 2)])
        self.assertFalse(primary(bad))
        self.assertEqual(bad["AP_small"]["ci95"], [0, 2])
        self.assertFalse(primary(stats([{"AP": -0.51, "AP_small": 2}] * 3)))

    def test_paired_resampling_and_missing(self):
        seeds = [17, 29, 43]
        names = ["tiny-12000", "small-12000"]
        rows = {}
        for i, seed in enumerate(seeds):
            for j, name in enumerate(names):
                rows[f"{name}-s{seed}"] = {
                    "scores": {
                        "AP": 0.2,
                        "AP_small": 0.1 * i + 0.01 * j,
                        "AP_by_class": {},
                    },
                    "latency_ms": [10 - j, 20],
                    "cold_s": 1,
                    "bytes": 100,
                    "fps": 50,
                }
        summary = aggregate(rows, names, seeds)
        self.assertTrue(summary["primary_pass"])
        delta = summary["paired"]["small-12000 minus tiny-12000"]
        self.assertAlmostEqual(delta["AP_small"]["ci95"][0], 1)
        self.assertAlmostEqual(delta["AP_small"]["ci95"][1], 1)
        self.assertAlmostEqual(delta["P50_change_pct"]["mean"], -10)
        del rows["small-12000-s29"]
        partial = aggregate(rows, names, seeds)
        self.assertIsNone(partial["primary_pass"])
        self.assertFalse(partial["paired"])

    def test_class_and_one_to_one(self):
        row = {"image_id": 1, "category_id": 3, "bbox": [0, 0, 2, 1], "score": 0.10}
        truth = {
            (1, 3): [{"id": 2, "bbox": [0, 0, 1, 1]}, {"id": 1, "bbox": [0, 0, 2, 1]}]
        }
        self.assertEqual(set(matched([row], truth)), {1})
        self.assertEqual(set(matched([row, row], truth)), {1, 2})
        self.assertFalse(
            matched([dict(row, category_id=1), dict(row, score=0.099)], truth)
        )
