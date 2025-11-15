from typing import Dict, Any
import torch
import torch.nn as nn

from .backbones import SwinBackbone
from .heads import IdentityBEVEncoder, SimpleDetectionHead


class BEVDet4DStudent(nn.Module):
    """Student model with temporal capability in BEV.

    This student accepts either:
    - a single frame:  images: (B, C, H, W)
    - a short sequence: images: (B, T, C, H, W)

    For sequences we run the backbone on each frame and average the features
    over the temporal dimension before the BEV encoder.
    """

    def __init__(
        self,
        in_channels: int = 3,
        bev_channels: int = 64,
        num_classes: int = 10,
        num_queries: int = 50,
        temporal_frames: int = 3,
    ):
        super().__init__()
        self.temporal_frames = temporal_frames
        self.backbone = SwinBackbone(in_channels=in_channels, bev_channels=bev_channels)
        self.bev_encoder = IdentityBEVEncoder()
        self.head = SimpleDetectionHead(
            bev_channels=bev_channels,
            num_classes=num_classes,
            num_queries=num_queries,
        )

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        images = batch["images"]
        if images.dim() == 5:
            # (B, T, C, H, W)
            B, T, C, H, W = images.shape
            images = images.view(B * T, C, H, W)
            feats = self.backbone(images)
            feats = feats.view(B, T, feats.shape[1], feats.shape[2], feats.shape[3])
            feats = feats.mean(dim=1)
        else:
            feats = self.backbone(images)

        bev = self.bev_encoder(feats)
        det = self.head(bev)

        return {
            "bev_features": {"s1": bev},
            "cls_logits": det["cls_logits"],
            "box_preds": det["box_preds"],
        }
