import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from pycocotools.coco import COCO

from benchmark import encode_boxes, evaluate
from detector import decode, letterbox
from prepare_training import CLASS_NAMES, choose_images, complete_image
from train_scale import learning_rate


class DetectionTest(unittest.TestCase):
    def test_frozen_ids_and_clipped_yolo_labels(self):
        categories = [{'id': i, 'name': name} for i, name in enumerate(CLASS_NAMES, 1)]
        images = [{'id': i, 'width': 10, 'height': 20} for i in (30, 10, 20)]
        annotations = [{'image_id': item['id'], 'category_id': 1, 'iscrowd': 0, 'bbox': [-4, 4, 9, 20]}
                       for item in images]
        sample = {'categories': categories, 'images': images, 'annotations': annotations}
        selected = choose_images(sample, 2, 2026, 0, required_ids=[20])
        self.assertEqual(selected, choose_images(sample, 2, 2026, 0, required_ids=[20]))
        self.assertIn(20, [item['id'] for item, _ in selected])
        self.assertEqual(selected[0][1], [(0, (0.25, 0.6, 0.5, 0.8))])

    def test_download_accepts_coco_png_signature_and_rejects_truncation(self):
        jpeg = b'\xff\xd8\x01\xff\xd9'
        png = b'\x89PNG\r\n\x1a\n\x00\x00\x00\x00IEND\xaeB`\x82'
        for image in (jpeg, png):
            self.assertTrue(complete_image(image))
            self.assertFalse(complete_image(image[:-1]))
        self.assertFalse(complete_image(b'<html>'))

    def test_same_update_numbers_yield_same_schedule(self):
        rates = [learning_rate(update, 18000, 400, 0.0018, 0.05) for update in (1, 400, 750, 18000)]
        self.assertAlmostEqual(rates[0], 0.0018 / 400)
        self.assertAlmostEqual(rates[1], 0.0018)
        self.assertLess(rates[2], rates[1])
        self.assertAlmostEqual(rates[-1], 0.0018 * 0.05)

    def test_two_input_resolutions_restore_the_same_source_box(self):
        original = np.zeros((120, 240, 3), dtype=np.uint8)
        for size in (384, 640):
            with self.subTest(size=size):
                _, scale, left, top = letterbox(original, size)
                output = np.asarray([[[52 * scale + left], [50 * scale + top], [28 * scale],
                                      [30 * scale], [0.9], [0.1]]], dtype=np.float32)
                boxes = decode(output, original.shape, scale, left, top)
                coco = encode_boxes(1, boxes, {0: 1, 1: 6})
                np.testing.assert_allclose(coco[0]['bbox'], [38, 35, 28, 30], atol=1e-4)

    def test_geometry_and_per_class_coco_ap(self):
        blank = np.zeros((24, 48, 3), dtype=np.uint8)
        _, scale, left, top = letterbox(blank, 96)
        # Brightest class score and a model-space box around image pixel box [8, 4, 16, 16].
        output = np.array([[[32], [48], [32], [32], [0.9], [0.1]]], dtype=np.float32)
        decoded = decode(output, blank.shape, scale, left, top)
        records = encode_boxes(1, decoded, {0: 1, 1: 6})
        self.assertEqual(records[0]['bbox'], [8, 4, 16, 16])
        coco = COCO()
        coco.dataset = {'info': {}, 'images': [{'id': 1, 'width': 48, 'height': 24}],
                        'categories': [{'id': 1, 'name': 'person'}, {'id': 6, 'name': 'bus'}],
                        'annotations': [{'id': 1, 'image_id': 1, 'category_id': 1, 'iscrowd': 0,
                                         'bbox': [8, 4, 16, 16], 'area': 256}]}
        coco.createIndex()
        with TemporaryDirectory() as directory:
            prediction = Path(directory) / 'predictions.json'
            prediction.write_text(json.dumps(records), encoding='utf-8')
            result = evaluate(coco, prediction, [1], [1, 6], per_class=True)
        self.assertAlmostEqual(result['AP'], 1)
        self.assertAlmostEqual(result['AP_small'], 1)
        self.assertAlmostEqual(result['AP_by_class']['person'], 1)
        self.assertIsNone(result['AP_by_class']['bus'])


if __name__ == '__main__':
    unittest.main()
