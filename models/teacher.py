from typing import Dict, Any
import torch
import torch.nn as nn

from .backbones import SwinBackbone
from .heads import IdentityBEVEncoder, SimpleDetectionHead


class BEVFusionTeacher(nn.Module):
    """Teacher model in BEV space.

    This teacher mimics a BEVFusion-style encoder:
    - backbone over images
    - BEV encoder
    - detection head
    """

    def __init__(
        self,
        in_channels: int = 3,
        bev_channels: int = 128,
        num_classes: int = 10,
        num_queries: int = 50,
    ):
        super().__init__()
        self.backbone = SwinBackbone(in_channels=in_channels, bev_channels=bev_channels)
        self.bev_encoder = IdentityBEVEncoder()
        self.head = SimpleDetectionHead(
            bev_channels=bev_channels,
            num_classes=num_classes,
            num_queries=num_queries,
        )

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        images = batch["images"]  # (B, C, H, W)
        feats = self.backbone(images)
        bev = self.bev_encoder(feats)
        det = self.head(bev)

        return {
            "bev_features": {"s1": bev},
            "cls_logits": det["cls_logits"],
            "box_preds": det["box_preds"],
        }
