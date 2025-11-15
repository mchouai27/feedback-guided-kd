import torch
import torch.nn as nn


class VoxelBackbone(nn.Module):
    """Placeholder voxel-style backbone.

    Provided for completeness in the framework. In this minimal demo
    it is not wired into the training script, but the module exists as
    a potential LiDAR branch in a real implementation.
    """

    def __init__(self, in_channels: int = 4, bev_channels: int = 64):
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
