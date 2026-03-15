from __future__ import annotations

import torch


def integrated_gradients(model, image: torch.Tensor, baseline: torch.Tensor | None = None, steps: int = 32, class_idx: int = 1) -> torch.Tensor:
    if baseline is None:
        baseline = torch.zeros_like(image)
    scaled_inputs = [baseline + (float(i) / steps) * (image - baseline) for i in range(steps + 1)]
    grads = []
    for x in scaled_inputs:
        x = x.clone().detach().requires_grad_(True)
        output = model(x)
        if isinstance(output, tuple):
            output = output[0]
        score = output[:, class_idx].mean()
        model.zero_grad(set_to_none=True)
        score.backward()
        grads.append(x.grad.detach())
    avg_grad = torch.stack(grads[:-1]).mean(dim=0)
    attrs = (image - baseline) * avg_grad
    return attrs.abs().sum(dim=1, keepdim=True)
