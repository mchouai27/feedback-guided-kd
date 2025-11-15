import torch
import torch.nn as nn


class IdentityBEVEncoder(nn.Module):
    """Identity BEV encoder.

    In a full system this could perform BEV aggregation or fusion. Here we
    simply pass the backbone feature map through.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
