"""Shared box transform and class-aware suppression. Pixel edges are half open."""

import torch
from torch import Tensor


def box_transform(values: Tensor, cell: Tensor, stride: int) -> Tensor:
    center = (values[..., :2].sigmoid() * 2 - 0.5 + cell) * stride
    radius = values[..., 2:4].clamp(-7, 5).exp() * (2 * stride)
    return torch.cat([center - radius, center + radius], -1)


def area(box: Tensor) -> Tensor:
    return (box[..., 2:] - box[..., :2]).clamp_min(0).prod(-1)


def intersection(a: Tensor, b: Tensor) -> Tensor:
    return (
        (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2]))
        .clamp_min(0)
        .prod(-1)
    )


def nms(
    boxes: Tensor, scores: Tensor, classes: Tensor, iou: float, max_det: int
) -> Tensor:
    """Greedy score order with stable ties, returning indices into the input."""
    if not 0 <= iou <= 1 or max_det < 1:
        raise ValueError("Invalid NMS settings")
    order = scores.argsort(descending=True, stable=True)
    keep = []
    sizes = area(boxes)
    while order.numel() and len(keep) < max_det:
        i, rest = order[0], order[1:]
        keep.append(i)
        overlap = intersection(boxes[i], boxes[rest])
        suppress = (classes[i] == classes[rest]) & (
            overlap > iou * (sizes[i] + sizes[rest] - overlap)
        )
        order = rest[~suppress]
    return torch.stack(keep) if keep else order


@torch.no_grad()
def decode(
    raw: tuple[Tensor, ...],
    strides: tuple[int, ...],
    conf: float = 0.001,
    iou: float = 0.7,
    max_det: int = 300,
) -> list[Tensor]:
    if len(raw) != len(strides) or not raw or not 0 <= conf <= 1:
        raise ValueError("Invalid pyramid or confidence")
    rows = []
    height, width = [k * strides[0] for k in raw[0].shape[-2:]]
    for level, stride in zip(raw, strides):
        b, _c, h, w = level.shape
        y, x = torch.meshgrid(
            torch.arange(h, device=level.device),
            torch.arange(w, device=level.device),
            indexing="ij",
        )
        values = level.permute(0, 2, 3, 1).float()
        xyxy = box_transform(values, torch.stack((x, y), -1), stride)
        xyxy[..., 0::2].clamp_(0, width)
        xyxy[..., 1::2].clamp_(0, height)
        prob, label = values[..., 5:].sigmoid().max(-1)
        score = prob * values[..., 4].sigmoid()
        rows.append(
            torch.cat([xyxy, score[..., None], label[..., None]], -1).reshape(b, -1, 6)
        )
    output = []
    for row in torch.cat(rows, 1):
        valid = (
            (row[:, 4] >= conf) & (area(row[:, :4]) > 0) & torch.isfinite(row).all(1)
        )
        row = row[valid]
        output.append(row[nms(row[:, :4], row[:, 4], row[:, 5], iou, max_det)])
    return output


def augment(
    image: Tensor, targets: Tensor, generator: torch.Generator, enabled: bool = True
) -> tuple[Tensor, Tensor]:
    """CPU RGB [0,1], CHW. Labels use class, x1, y1, x2, y2 in pixels."""
    if not enabled:
        return image, targets
    flip, gain = torch.rand(2, generator=generator)
    if flip < 0.5:
        image = image.flip(-1)
        targets = targets.clone()
        targets[:, [1, 3]] = image.shape[-1] - targets[:, [3, 1]]
    return (image * (0.8 + 0.4 * gain)).clamp(0, 1), targets
