import torch
import torch.nn as nn

from autohdr.models.blocks import ConvBlock, ResidualBlock


class MaskNet(nn.Module):
    def __init__(self, in_ch: int = 5):
        super().__init__()
        ch = 64
        self.net = nn.Sequential(
            ConvBlock(in_ch, ch, k=3, s=1),
            ResidualBlock(ch),
            nn.Conv2d(ch, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))



