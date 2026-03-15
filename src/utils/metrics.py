from __future__ import annotations

import numpy as np
import torch


def dice_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    pred = pred.float().reshape(-1)
    target = target.float().reshape(-1)
    inter = (pred * target).sum()
    return float((2 * inter + eps) / (pred.sum() + target.sum() + eps))


def iou_score(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    pred = pred.float().reshape(-1)
    target = target.float().reshape(-1)
    inter = (pred * target).sum()
    union = pred.sum() + target.sum() - inter
    return float((inter + eps) / (union + eps))


def mae_count(pred_count: int, true_count: int) -> float:
    return float(abs(pred_count - true_count))


def connected_component_count(mask: np.ndarray, min_area: int = 1) -> int:
    from skimage.measure import label, regionprops
    lbl = label(mask > 0)
    return sum(1 for region in regionprops(lbl) if region.area >= min_area)
