import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from pycocotools.coco import COCO

from sampling import draw_plan, exposure, partitions, resume_steps, size_index
from sampling_diagnostics import diagnose, select_cases


def fixture_pool():
    counts = np.zeros((4, 6, 3), dtype=int)
    counts[0, 0, 0] = 2
    counts[0, 1, 1] = 1
    counts[1:, 0, 2] = 1
    return {'image_ids': [11, 12, 13, 14], 'counts': counts.tolist()}


class SamplingTest(unittest.TestCase):
    def test_sampling_is_repeatable_and_preserves_the_update_budget(self):
        pool = fixture_pool()
        uniform = draw_plan(pool, 'uniform', 2, 3, 2026, 4, 2400)
        weighted = draw_plan(pool, 'small', 2, 3, 2026, 4, 2400)
        np.testing.assert_array_equal(weighted, draw_plan(pool, 'small', 2, 3, 2026, 4, 2400))
        self.assertFalse(np.array_equal(weighted, draw_plan(pool, 'small', 2, 3, 2027, 4, 2400)))
        self.assertEqual(uniform.size // 16, weighted.size // 16)
        self.assertEqual(set(np.unique(weighted)), {0, 1, 2, 3})
        a, b = exposure(pool, uniform), exposure(pool, weighted)
        self.assertGreater(b['small_image_draws'], a['small_image_draws'])
        self.assertEqual(b['instances_by_class_and_size'][0][0], 2 * b['small_image_draws'])
        self.assertEqual(b['class_cooccurrence'][0][1], b['small_image_draws'])
        with self.assertRaises(ValueError):
            draw_plan(pool, 'small', 4, 3, 2026, 4, 2400)

    def test_split_guard_and_coco_area_boundaries(self):
        manifest = {'small': {'image_ids': [11, 12]}, 'development': {'image_ids': [30]},
                    'evaluation_image_ids': [40, 50]}
        self.assertEqual(partitions(manifest, [12, 11], [30]), [11, 12])
        with self.assertRaises(ValueError):
            partitions(manifest, [11, 40], [30])
        manifest['evaluation_image_ids'].append(12)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            partitions(manifest, [11, 12], [30])
        self.assertEqual([size_index(a) for a in (1024, 1025, 9216, 9217)], [0, 1, 1, 2])

    def test_resume_keeps_the_committed_prefix_of_the_step_log(self):
        with TemporaryDirectory() as work:
            path = Path(work) / 'steps.jsonl'
            path.write_text('{"update":1}\n{"update":2}\n{"update":3}\n{"update":', encoding='utf-8')
            resume_steps(path, 2)
            self.assertEqual([json.loads(row)['update'] for row in path.read_text().splitlines()], [1, 2])
            self.assertTrue(next(Path(work).glob('uncommitted-*.jsonl')).is_file())
            with self.assertRaises(ValueError):
                resume_steps(path, 3)

    def test_diagnostic_distinguishes_recovery_and_regression_on_the_same_images(self):
        coco = COCO()
        coco.dataset = {'info': {}, 'categories': [{'id': 1, 'name': 'person'}],
                        'images': [{'id': i, 'width': 64, 'height': 64} for i in (1, 2)],
                        'annotations': [
                            {'id': i, 'image_id': i, 'category_id': 1, 'bbox': [1, 1, 12, 12],
                             'area': 144, 'iscrowd': 0} for i in (1, 2)
                        ]}
        coco.createIndex()
        with TemporaryDirectory() as work:
            paths, agreements = [], []
            for i in (1, 2):
                target = Path(work) / f'{i}.json'
                target.write_text(json.dumps([
                    {'image_id': i, 'category_id': 1, 'bbox': [1, 1, 12, 12], 'score': .75},
                    {'image_id': i, 'category_id': 1, 'bbox': [30, 30, 12, 12], 'score': .50},
                ]))
                counts, matches = diagnose(coco, target, [1, 2], {1: 'person'}, .10)
                self.assertEqual([counts['small'][key] for key in ('tp', 'fp', 'fn')], [1, 1, 1])
                paths.append(target)
                agreements.append(matches)
            cases = select_cases(coco, agreements, paths, {1: 'person'}, .10)
            self.assertEqual(cases['examples']['recovered']['image_id'], 2)
            self.assertEqual(cases['examples']['regressed']['image_id'], 1)


if __name__ == '__main__':
    unittest.main()
