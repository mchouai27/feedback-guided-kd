from typing import Dict
import torch
import torch.nn as nn


class SimpleDetectionHead(nn.Module):
    """Simple detection head producing class logits and 3D box predictions.

    - input: BEV features (B, C, H, W)
    - output:
        cls_logits: (B, num_queries, num_classes)
        box_preds:  (B, num_queries, 7)  # 3D center + size + yaw (example)
    """

    def __init__(self, bev_channels: int, num_classes: int, num_queries: int):
        super().__init__()
        self.num_queries = num_queries
        self.num_classes = num_classes

        self.pool = nn.AdaptiveAvgPool2d((num_queries, 1))

        self.cls_head = nn.Sequential(
            nn.Conv1d(bev_channels, bev_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(bev_channels, num_classes, kernel_size=1),
        )
        self.box_head = nn.Sequential(
            nn.Conv1d(bev_channels, bev_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(bev_channels, 7, kernel_size=1),
        )

    def forward(self, bev_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C, H, W = bev_feats.shape
        pooled = self.pool(bev_feats)          # (B, C, Q, 1)
        pooled = pooled.squeeze(-1)            # (B, C, Q)

        cls_logits = self.cls_head(pooled)     # (B, num_classes, Q)
        box_preds = self.box_head(pooled)      # (B, 7, Q)

        cls_logits = cls_logits.permute(0, 2, 1).contiguous()
        box_preds = box_preds.permute(0, 2, 1).contiguous()

        return {"cls_logits": cls_logits, "box_preds": box_preds}
