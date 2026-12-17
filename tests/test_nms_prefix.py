"""Differential tests against uncapped OpenCV and the original decoder."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from detector import CONFIDENCE, MAX_DETECTIONS, NMS_IOU
from paired_inference import tiny_boxes as reference
from prefix_inference import prefix_indices, tiny_boxes


def compare(boxes, scores, labels):
    full = cv2.dnn.NMSBoxesBatched(boxes, scores, labels, CONFIDENCE, NMS_IOU)
    ids = prefix_indices(boxes, scores, labels)
    np.testing.assert_array_equal(ids, np.asarray(full).reshape(-1)[:MAX_DETECTIONS])
    return ids


class TestPrefix(unittest.TestCase):
    def test_equal_confidence(self):
        for n in [0, 1, 299, 300, 301, 511, 512, 513, 1024, 1025, 3072]:
            with self.subTest(n=n):
                ids = compare([[3 * i, 0, 1, 1] for i in range(n)], [0.75] * n, [0] * n)
                np.testing.assert_array_equal(ids, np.arange(min(n, MAX_DETECTIONS)))

    def test_dense_prefix_and_lower_ranked_survivors(self):
        calls = []
        original = cv2.dnn.NMSBoxesBatched

        def trace(*args, **kwargs):
            calls.append(kwargs.get("top_k"))
            return original(*args, **kwargs)

        self.enterContext(patch.object(cv2.dnn, "NMSBoxesBatched", trace))
        boxes = [[0, 0, 3, 3]] * 1100 + [[4 * i, 0, 3, 3] for i in range(1, 1001)]
        ids = compare(boxes, [0.8] * 1100 + [0.7] * 1000, [0] * 2100)
        assert calls == [None, 512, 1024, 2048]
        assert len(ids) == 300 and ids[-1] == 1398

    def test_full_fallback_and_score_boundary(self):
        boxes = [[1, 1, 10, 10]] * 2050
        ids = compare(
            boxes, [CONFIDENCE, 0.0, 0.7, 0.8] + [0.4] * 2046, [0, 1, 2, 3] + [3] * 2046
        )
        np.testing.assert_array_equal(ids, [3, 2])

    def test_mixed_overlap_and_ties(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                rng = np.random.default_rng(seed)
                boxes = rng.integers(1, 150, (1600, 4)).tolist()
                scores = rng.choice([0.0, CONFIDENCE, 0.2, 0.5, 0.8], 1600).tolist()
                labels = rng.integers(0, 6, 1600).tolist()
                compare(boxes, scores, labels)

    def test_decoded_tensor(self):
        for value in [-80.0, 0.0, 80.0]:
            with self.subTest(value=value):
                outputs = [
                    np.full((1, 11, w, w), value, dtype=np.float32)
                    for w in (48, 24, 12)
                ]
                actual, expected = tiny_boxes(outputs, 384), reference(outputs, 384)
                assert actual.dtype == expected.dtype
                np.testing.assert_array_equal(actual, expected)
