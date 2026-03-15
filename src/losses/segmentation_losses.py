from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)[:, 1]
        target = (target > 0).float()
        inter = (probs * target).sum(dim=(1, 2))
        denom = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return 1 - dice.mean()


class BoundaryLoss(nn.Module):
    """A pragmatic boundary-aware loss using Sobel gradients on probabilities and masks."""
    def __init__(self):
        super().__init__()
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sy = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sx', sx)
        self.register_buffer('sy', sy)

    def gradients(self, x: torch.Tensor) -> torch.Tensor:
        gx = F.conv2d(x, self.sx, padding=1)
        gy = F.conv2d(x, self.sy, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)[:, 1:2]
        target = (target > 0).float().unsqueeze(1)
        gp = self.gradients(probs)
        gt = self.gradients(target)
        return F.l1_loss(gp, gt)


class CompositeSegmentationLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0, boundary_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.dice = DiceLoss()
        self.boundary = BoundaryLoss()

    def forward(self, outputs, target: torch.Tensor) -> torch.Tensor:
        if isinstance(outputs, tuple):
            logits, aux_outputs = outputs
        else:
            logits, aux_outputs = outputs, []
        loss = self.dice_weight * self.dice(logits, target) + self.boundary_weight * self.boundary(logits, target)
        if aux_outputs:
            aux_loss = 0.0
            for aux in aux_outputs:
                aux = F.interpolate(aux, size=target.shape[-2:], mode='bilinear', align_corners=False)
                aux_loss = aux_loss + self.dice(aux, target)
            loss = loss + 0.2 * aux_loss / len(aux_outputs)
        return loss
