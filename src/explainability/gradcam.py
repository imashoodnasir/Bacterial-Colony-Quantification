from __future__ import annotations

import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_module):
        self.model = model
        self.target_module = target_module
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def fwd_hook(_, __, output):
            self.activations = output.detach()

        def bwd_hook(_, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_module.register_forward_hook(fwd_hook)
        self.target_module.register_full_backward_hook(bwd_hook)

    def __call__(self, image: torch.Tensor, class_idx: int = 1) -> torch.Tensor:
        self.model.zero_grad(set_to_none=True)
        output = self.model(image)
        if isinstance(output, tuple):
            output = output[0]
        score = output[:, class_idx].mean()
        score.backward(retain_graph=True)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=image.shape[-2:], mode='bilinear', align_corners=False)
        cam = cam.squeeze(1)
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam
