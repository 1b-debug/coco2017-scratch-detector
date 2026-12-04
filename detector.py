"""YOLO11 ONNX inference, letterboxing and class-aware postprocessing."""

import ast

import cv2
import numpy as np
import onnxruntime as ort


CONFIDENCE = 0.001
NMS_IOU = 0.7
MAX_DETECTIONS = 300


def xyxy_to_xywh(x1, y1, x2, y2):
    """Map original-image corners to the top-left/width/height convention used by COCO and MOT."""
    return x1, y1, x2 - x1, y2 - y1


def letterbox(image, size):
    height, width = image.shape[:2]
    scale = size / max(height, width)
    resized_width, resized_height = round(width * scale), round(height * scale)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    left, top = (size - resized_width) // 2, (size - resized_height) // 2
    padded = cv2.copyMakeBorder(
        resized, top, size - resized_height - top, left, size - resized_width - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, scale, left, top


def decode(output, original_shape, scale, left, top):
    height, width = original_shape[:2]
    class_scores = output[0, 4:, :]
    category = class_scores.argmax(axis=0)
    confidence = class_scores[category, np.arange(category.size)]
    keep = confidence >= CONFIDENCE
    if not keep.any():
        return []

    boxes = output[0, :4].T[keep]  # center-x, center-y, width, height
    boxes[:, :2] -= boxes[:, 2:] / 2
    confidence, category = confidence[keep], category[keep]
    selected = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), confidence.tolist(), category.tolist(), CONFIDENCE, NMS_IOU,
    )
    if len(selected) == 0:
        return []
    selected = np.asarray(selected).reshape(-1)[:MAX_DETECTIONS]

    corners = boxes[selected]
    corners[:, 2:] += corners[:, :2]
    corners[:, [0, 2]] = np.clip((corners[:, [0, 2]] - left) / scale, 0, width)
    corners[:, [1, 3]] = np.clip((corners[:, [1, 3]] - top) / scale, 0, height)
    return np.column_stack((corners, confidence[selected], category[selected])).tolist()


class Detector:
    def __init__(self, weights, size, device):
        self.size = size
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False  # Required by DirectML.
        options.intra_op_num_threads = 4
        for dimension, value in (("batch", 1), ("height", size), ("width", size)):
            options.add_free_dimension_override_by_name(dimension, value)
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if device == "dml" else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(weights), sess_options=options, providers=providers)
        self.provider = self.session.get_providers()[0]
        if self.provider != providers[0]:
            raise RuntimeError(f"Expected {providers[0]}, got {self.provider}")
        self.input_name = self.session.get_inputs()[0].name
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])

    def predict(self, image):
        tensor, scale, left, top = letterbox(image, self.size)
        output = self.session.run(None, {self.input_name: tensor})[0]
        return decode(output, image.shape, scale, left, top)
