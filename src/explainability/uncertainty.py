from __future__ import annotations

import torch


def enable_dropout(module):
    if module.__class__.__name__.startswith('Dropout'):
        module.train()


def mc_dropout_predict(model, image: torch.Tensor, passes: int = 10):
    model.eval()
    model.apply(enable_dropout)
    preds = []
    with torch.no_grad():
        for _ in range(passes):
            out = model(image)
            if isinstance(out, tuple):
                out = out[0]
            probs = torch.softmax(out, dim=1)[:, 1:2]
            preds.append(probs)
    stack = torch.stack(preds, dim=0)
    mean = stack.mean(dim=0)
    var = stack.var(dim=0)
    return mean, var
