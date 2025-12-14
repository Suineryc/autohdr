from typing import Tuple

import torch
import torch.nn as nn

from autohdr.models.blocks import ConvBlock, ResidualBlock, Downsample


class SmallEncoder(nn.Module):
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBlock(3, 32, k=5, s=2),
            ConvBlock(32, 64, k=3, s=2),
            ResidualBlock(64),
            Downsample(64, 128),
            ResidualBlock(128),
            Downsample(128, 256),
            ResidualBlock(256),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        return self.head(feat)


class ConvNeXtEncoder(nn.Module):
    def __init__(self, out_dim: int = 256, pretrained: bool = False):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("timm is required for ConvNeXtEncoder") from e
        self.model = timm.create_model(
            "convnext_tiny", pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        self.proj = nn.Sequential(
            nn.Linear(self.model.num_features, out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model(x)
        return self.proj(feat)


def build_encoder(use_pretrained: bool, out_dim: int) -> nn.Module:
    if use_pretrained:
        try:
            return ConvNeXtEncoder(out_dim=out_dim, pretrained=True)
        except Exception:
            # Fallback silently to small encoder if pretrained weights missing
            return SmallEncoder(out_dim=out_dim)
    return SmallEncoder(out_dim=out_dim)



