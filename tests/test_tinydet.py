"""CPU checks for the optional torch training stack, independent of COCO files."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("TinyDet needs the training stack with torch")

import torch
from torchvision.ops import batched_nms, generalized_box_iou

from tinydet import TinyDet, augment, decode, detection_loss, export_onnx, nms
from tinydet.boxes import box_transform
from tinydet.loss import assign, giou


class TinyDetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(3, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.state = torch.random.get_rng_state()
        torch.manual_seed(902)

    def tearDown(self):
        torch.random.set_rng_state(self.state)

    def test_factorial_models_and_finite_gradients(self):
        images = torch.rand(2, 3, 64, 96)
        labels = [
            torch.tensor([[0.0, 0.0, 0.0, 0.1, 0.2], [5.0, 6.0, 10.0, 95.0, 62.0]]),
            torch.empty(0, 5),
        ]
        counts = {}
        for small in (False, True):
            for light in (False, True):
                with self.subTest(small=small, light=light):
                    model = TinyDet(small=small, light=light)
                    counts[small, light] = sum(p.numel() for p in model.parameters())
                    raw = model(images)
                    strides = (4, 8, 16, 32) if small else (8, 16, 32)
                    self.assertEqual(model.strides, strides)
                    self.assertEqual(
                        [tuple(t.shape) for t in raw],
                        [(2, 11, 64 // s, 96 // s) for s in strides],
                    )
                    loss, parts = detection_loss(raw, labels, strides)
                    self.assertTrue(torch.isfinite(loss))
                    self.assertGreaterEqual(parts["positives"].item(), 2)
                    loss.backward()
                    for name, p in model.named_parameters():
                        self.assertIsNotNone(p.grad, name)
                        self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertLess(counts[small, True], counts[small, False])
        self.assertGreater(counts[True, False], counts[False, False])

    def test_background_only_updates_objectness(self):
        raw = (torch.zeros(2, 11, 5, 5, requires_grad=True),)
        loss, parts = detection_loss(raw, [torch.empty(0, 5)] * 2, (8,))
        for key in ("positives", "box", "cls"):
            self.assertEqual(parts[key].item(), 0.0)
        self.assertGreater(parts["obj"].item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(raw[0].grad).all())
        self.assertTrue((raw[0].grad[:, 4] > 0).all())
        self.assertEqual(raw[0].grad[:, :4].count_nonzero().item(), 0)
        self.assertEqual(raw[0].grad[:, 5:].count_nonzero().item(), 0)
        for row in decode(raw, (8,), conf=0.9):
            self.assertEqual(tuple(row.shape), (0, 6))

    def test_collision_and_corner(self):
        # Same centre and size, stable label order. At (1,1) both neighbours fall outside.
        labels = torch.tensor([[2.0, 0.0, 0.0, 2.0, 2.0], [3.0, 0.0, 0.0, 2.0, 2.0]])
        tiny, coarse = assign([labels, labels], (4, 8), 32, 32, 6, torch.device("cpu"))
        self.assertEqual(tiny[0].tolist(), [0, 64])
        self.assertEqual(tiny[2][:, 0].tolist(), [2.0, 2.0])
        self.assertEqual(coarse[0].numel(), 0)

    def test_decode_geometry_score_and_class(self):
        raw = torch.full((1, 7, 6, 7), -30.0)
        raw[0, :, 2, 3] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0])
        one = raw[0, :, 2, 3].reshape(1, -1)
        # At stride 8 the zero logits mean centre (28,20), width and height 32.
        expected = torch.tensor([[12.0, 4.0, 44.0, 36.0]])
        self.assertTrue(
            torch.equal(box_transform(one, torch.tensor([[3, 2]]), 8), expected)
        )
        result = decode((raw,), (8,), conf=0.25)[0]
        self.assertTrue(torch.equal(result[:, :4], expected))
        self.assertEqual(result[0, 4:].tolist(), [0.25, 1.0])
        self.assertEqual(len(decode((raw,), (8,), conf=0.2501)[0]), 0)

    def test_nms_and_giou_reference(self):
        xy = torch.rand(80, 2) * 15
        boxes = torch.cat([xy, xy + 2 + torch.rand(80, 2) * 30], dim=1)
        scores = torch.randperm(80).float() / 80
        labels = torch.arange(80) % 3
        other = boxes.roll(1, 0)
        torch.testing.assert_close(
            giou(boxes, other),
            generalized_box_iou(boxes, other).diag(),
            atol=1e-6,
            rtol=1e-6,
        )
        for iou in (0.0, 0.3, 0.7, 1.0):
            ref = batched_nms(boxes, scores, labels, iou)
            self.assertTrue(torch.equal(nms(boxes, scores, labels, iou, 20), ref[:20]))
        same = boxes[:1].expand(3, 4)
        ids = nms(same, torch.ones(3), torch.tensor([0, 0, 1]), 0.5, 10)
        self.assertEqual(ids.tolist(), [0, 2])

    def test_augmentation_mirrors_edges_and_preserves_original(self):
        image = torch.arange(24).reshape(3, 2, 4).float() / 32
        targets = torch.tensor([[1.0, 0.0, 0.0, 1.0, 2.0]])
        gen = torch.Generator().manual_seed(0)
        original = gen.get_state()
        unchanged = augment(image, targets, gen, enabled=False)
        self.assertIs(unchanged[0], image)
        self.assertIs(unchanged[1], targets)
        self.assertTrue(torch.equal(original, gen.get_state()))
        flipped, boxes = augment(image, targets, gen)
        self.assertEqual(boxes.tolist(), [[1.0, 3.0, 0.0, 4.0, 2.0]])
        self.assertEqual(targets[0, 1].item(), 0.0)
        self.assertEqual(flipped[0, 0, -1].item(), 0.0)
        again = augment(image, targets, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(flipped, again[0]))
        self.assertTrue(torch.equal(boxes, again[1]))

    def test_invalid_training_inputs(self):
        with self.assertRaises(ValueError):
            TinyDet()(torch.zeros(1, 3, 31, 32))
        for bad in (
            [6, 0, 0, 1, 1],
            [1, 8, 0, 8, 1],
            [2, -1, 0, 4, 3],
            [0.4, 0, 0, 5, 3],
            [2, 1, 0, float("nan"), 4],
        ):
            with self.assertRaises(ValueError):
                detection_loss((torch.zeros(1, 11, 1, 1),), [torch.tensor([bad])], (8,))

    @unittest.skipUnless(
        importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("onnx"),
        "ONNX export check needs onnx and onnxruntime",
    )
    def test_onnx_cpu_dynamic_batch(self):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        with TemporaryDirectory() as folder, torch.no_grad():
            for small in (False, True):
                for light in (False, True):
                    model = TinyDet(small=small, light=light).eval()
                    path = Path(folder) / f"network-{small}-{light}.onnx"
                    export_onnx(model, path, size=64)
                    session = ort.InferenceSession(
                        str(path), options, providers=["CPUExecutionProvider"]
                    )
                    images = torch.rand(2, 3, 64, 64)
                    results = session.run(None, {"images": images.numpy()})
                    for ref, value in zip(model(images), results, strict=True):
                        torch.testing.assert_close(
                            ref, torch.from_numpy(value), atol=2e-4, rtol=2e-5
                        )
