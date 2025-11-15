import torch
import torch.nn as nn


class SwinBackbone(nn.Module):
    """Very lightweight Swin-style backbone for image features.

    This is not a real Swin implementation. It is a simple ConvNet with
    similar input/output semantics:
    - input: (B, C, H, W)
    - output: (B, bev_channels, H/4, W/4)
    """

    def __init__(self, in_channels: int = 3, bev_channels: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, bev_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(bev_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
