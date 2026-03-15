from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import ConvBNReLU, CBAMBlock, UpBlock
from src.models.swin_like import SwinLikeBlock


class HATUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 32,
        encoder_depth: int = 4,
        transformer_heads: int = 4,
        transformer_window: int = 4,
        transformer_shift: int = 2,
        dropout: float = 0.1,
        use_deep_supervision: bool = True,
    ):
        super().__init__()
        self.use_deep_supervision = use_deep_supervision
        widths = [base_channels * (2 ** i) for i in range(encoder_depth)]

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev = in_channels
        for w in widths:
            self.encoders.append(ConvBNReLU(prev, w))
            self.pools.append(nn.MaxPool2d(2))
            prev = w

        bottleneck_ch = widths[-1] * 2
        self.bottleneck = ConvBNReLU(widths[-1], bottleneck_ch)
        self.bottleneck_attn = CBAMBlock(bottleneck_ch)
        self.swin1 = SwinLikeBlock(bottleneck_ch, transformer_heads, transformer_window, 0, dropout)
        self.swin2 = SwinLikeBlock(bottleneck_ch, transformer_heads, transformer_window, transformer_shift, dropout)

        rev_widths = list(reversed(widths))
        self.up_blocks = nn.ModuleList()
        self.skip_attn = nn.ModuleList()
        current = bottleneck_ch
        for w in rev_widths:
            self.skip_attn.append(CBAMBlock(w))
            self.up_blocks.append(UpBlock(current, w, w))
            current = w

        self.final = nn.Conv2d(widths[0], num_classes, kernel_size=1)
        if self.use_deep_supervision:
            self.aux_heads = nn.ModuleList([nn.Conv2d(w, num_classes, kernel_size=1) for w in rev_widths[:-1]])

    def forward(self, x: torch.Tensor):
        skips = []
        out = x
        for enc, pool in zip(self.encoders, self.pools):
            out = enc(out)
            skips.append(out)
            out = pool(out)

        out = self.bottleneck(out)
        out = self.bottleneck_attn(out)
        out = self.swin1(out)
        out = self.swin2(out)

        aux_outputs = []
        for i, (up, skip_attn) in enumerate(zip(self.up_blocks, self.skip_attn)):
            skip = skip_attn(skips[-(i + 1)])
            out = up(out, skip)
            if self.use_deep_supervision and i < len(self.up_blocks) - 1:
                aux_outputs.append(self.aux_heads[i](out))

        logits = self.final(out)
        if self.use_deep_supervision:
            return logits, aux_outputs
        return logits
