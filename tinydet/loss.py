"""Center assignment with deterministic collision resolution and a GIoU objective."""

import torch
import torch.nn.functional as F
from torch import Tensor

from .boxes import area, box_transform, intersection


def giou(pred: Tensor, target: Tensor) -> Tensor:
    inter = intersection(pred, target)
    union = (area(pred) + area(target) - inter).clamp_min(1e-7)
    outer = (
        (
            torch.maximum(pred[:, 2:], target[:, 2:])
            - torch.minimum(pred[:, :2], target[:, :2])
        )
        .prod(-1)
        .clamp_min(1e-7)
    )
    return inter / union - (outer - union) / outer


def assign(
    targets: list[Tensor],
    strides: tuple[int, ...],
    height: int,
    width: int,
    classes: int,
    device: torch.device,
) -> tuple:
    """One scale per GT. Assign center plus the closest horizontal and vertical neighbors."""
    labels = torch.cat(targets).to(device=device, dtype=torch.float32)
    batch = torch.cat(
        [
            torch.full((len(t),), i, dtype=torch.long, device=device)
            for i, t in enumerate(targets)
        ]
    )
    boxes = labels[:, 1:]
    size = boxes[:, 2:] - boxes[:, :2]
    valid = (
        (size > 0).all(1)
        & (boxes[:, :2] >= 0).all(1)
        & (boxes[:, 2] <= width)
        & (boxes[:, 3] <= height)
        & (labels[:, 0] >= 0)
        & (labels[:, 0] < classes)
        & (labels[:, 0] == labels[:, 0].floor())
    )
    if not valid.all():
        raise ValueError("Invalid class or xyxy box outside image")
    centers = (boxes[:, 2:] + boxes[:, :2]) * 0.5
    scales = labels.new_tensor(strides)
    best = (size.prod(1).sqrt()[:, None].log2() - (4 * scales).log2()).abs().argmin(1)
    result = []
    for index, stride in enumerate(strides):
        mask = best == index
        xy = centers[mask] / stride
        base = xy.floor().long()
        shift = torch.where(xy - base < 0.5, -1, 1)
        offsets = base.new_tensor([[0, 0], [1, 0], [0, 1]])
        cells = base[:, None] + shift[:, None] * offsets
        h, w = height // stride, width // stride
        inside = ((cells >= 0) & (cells < base.new_tensor([w, h]))).all(2)
        obj, _ = inside.nonzero(as_tuple=True)
        cells = cells[inside]
        linear = (batch[mask][obj] * h + cells[:, 1]) * w + cells[:, 0]
        dist = (cells + 0.5 - xy[obj]).square().sum(1)
        order = dist.argsort(stable=True)
        order = order[linear[order].argsort(stable=True)]
        sorted_cells = linear[order]
        first = torch.ones_like(sorted_cells, dtype=torch.bool)
        first[1:] = sorted_cells[1:] != sorted_cells[:-1]
        keep = order[first]
        result.append((linear[keep], cells[keep], labels[mask][obj[keep]]))
    return tuple(result)


def detection_loss(
    raw: tuple[Tensor, ...], targets: list[Tensor], strides: tuple[int, ...]
) -> tuple[Tensor, dict[str, Tensor]]:
    if not raw or len(raw) != len(strides) or len(targets) != raw[0].shape[0]:
        raise ValueError("Inconsistent pyramid or batch")
    b, c, h, w = raw[0].shape
    assignments = assign(
        targets, strides, h * strides[0], w * strides[0], c - 5, raw[0].device
    )
    n = sum(len(ids) for ids, _, _ in assignments)
    total_box = total_cls = total_obj = raw[0].new_zeros((), dtype=torch.float32)
    for level, stride, (ids, cells, labels) in zip(raw, strides, assignments):
        flat = level.permute(0, 2, 3, 1).reshape(-1, c).float()
        positive = flat[ids]
        pred = box_transform(positive, cells, stride)
        total_box = total_box + (1 - giou(pred, labels[:, 1:])).sum()
        cls_target = torch.zeros_like(positive[:, 5:])
        cls_target.scatter_(1, labels[:, :1].long(), 1.0)
        total_cls = total_cls + F.binary_cross_entropy_with_logits(
            positive[:, 5:], cls_target, reduction="sum"
        )
        obj_target = torch.zeros_like(flat[:, 4])
        obj_target[ids] = 1
        residual = (flat[:, 4].sigmoid() - obj_target).square()
        total_obj = (
            total_obj
            + (
                residual
                * F.binary_cross_entropy_with_logits(
                    flat[:, 4], obj_target, reduction="none"
                )
            ).sum()
        )
    denom = max(n, b)
    loss = (5 * total_box + total_cls + total_obj) / denom
    return loss, {
        "box": total_box.detach() / denom,
        "cls": total_cls.detach() / denom,
        "obj": total_obj.detach() / denom,
        "positives": loss.new_tensor(n),
    }
