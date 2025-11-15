from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from .feedback_maps import generate_feedback_maps


class FGKDLoss(nn.Module):
    """Feedback-Guided Knowledge Distillation loss.

    Combines:
    - feature-level distillation with feedback weighting,
    - classification distillation (KL with temperature),
    - bounding box regression distillation,
    - false-positive regularisation,
    - ground-truth detection loss.
    """

    def __init__(
        self,
        feature_weight: float = 1.0,
        cls_weight: float = 1.0,
        box_weight: float = 2.0,
        depth_weight: float = 0.0,
        fp_weight: float = 0.5,
        gt_weight: float = 1.0,
        temperature: float = 3.0,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.5,
        f_min: float = 0.2,
    ):
        super().__init__()
        self.feature_weight = feature_weight
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.depth_weight = depth_weight
        self.fp_weight = fp_weight
        self.gt_weight = gt_weight

        self.temperature = temperature
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.f_min = f_min

        self.adapters = nn.ModuleDict()

    def forward(self, s_out: Dict, t_out: Dict, batch: Dict) -> Dict[str, torch.Tensor]:
        losses: Dict[str, torch.Tensor] = {}

        fb_maps = generate_feedback_maps(
            student_outputs=s_out,
            teacher_outputs=t_out,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            f_min=self.f_min,
        )

        losses["feature"] = self.feature_weight * self._feature_loss(
            s_out["bev_features"], t_out["bev_features"], fb_maps
        )
        losses["cls"] = self.cls_weight * self._cls_loss(
            s_out["cls_logits"], t_out["cls_logits"]
        )
        losses["box"] = self.box_weight * self._box_loss(
            s_out["box_preds"], t_out["box_preds"]
        )
        losses["fp"] = self.fp_weight * self._false_positive_loss(
            s_out["cls_logits"], t_out["cls_logits"]
        )
        losses["gt"] = self.gt_weight * self._gt_loss(s_out, batch)

        total = sum(losses.values())
        losses["total"] = total
        return losses

    def _feature_loss(
        self,
        s_feats: Dict[str, torch.Tensor],
        t_feats: Dict[str, torch.Tensor],
        fb_maps: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        device = next(iter(s_feats.values())).device
        loss = torch.tensor(0.0, device=device)
        count = 0

        for scale, s in s_feats.items():
            if scale not in t_feats or scale not in fb_maps:
                continue
            t = t_feats[scale]
            f = fb_maps[scale]
            if s.shape[1] != t.shape[1]:
                key = f"adapter_{scale}"
                if key not in self.adapters:
                    self.adapters[key] = nn.Conv2d(s.shape[1], t.shape[1], kernel_size=1).to(device)
                s = self.adapters[key](s)

            diff = (s - t.detach()) ** 2  # (B, C, H, W)
            diff_mean = diff.mean(dim=1, keepdim=True)  # (B, 1, H, W)

            if f.dim() == 3:
                f = f.unsqueeze(-1)
            diff_weighted = diff_mean * f
            loss = loss + diff_weighted.mean()
            count += 1

        if count == 0:
            return torch.tensor(0.0, device=device)
        return loss / count

    def _cls_loss(self, s_logits: torch.Tensor, t_logits: torch.Tensor) -> torch.Tensor:
        s_logp = F.log_softmax(s_logits / self.temperature, dim=-1)
        t_p = F.softmax(t_logits / self.temperature, dim=-1)
        return F.kl_div(s_logp, t_p, reduction="batchmean") * (self.temperature ** 2)

    def _box_loss(self, s_boxes: torch.Tensor, t_boxes: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(s_boxes, t_boxes.detach())

    def _false_positive_loss(
        self, s_logits: torch.Tensor, t_logits: torch.Tensor, threshold: float = 0.1
    ) -> torch.Tensor:
        t_p = F.softmax(t_logits, dim=-1)
        t_conf, _ = t_p.max(dim=-1)
        bg_mask = (t_conf < threshold).float()

        s_p = F.softmax(s_logits, dim=-1)
        s_conf, _ = s_p.max(dim=-1)
        fp_loss = -torch.log(1.0 - s_conf.clamp(max=0.999) + 1e-8) * bg_mask
        denom = bg_mask.sum()
        if denom == 0:
            return torch.tensor(0.0, device=s_logits.device)
        return fp_loss.sum() / denom

    def _gt_loss(self, s_out: Dict, batch: Dict) -> torch.Tensor:
        if "gt_labels" not in batch or "gt_boxes" not in batch:
            return torch.tensor(0.0, device=s_out["cls_logits"].device)
        cls_logits = s_out["cls_logits"]
        gt_labels = batch["gt_labels"]
        B, Q, C = cls_logits.shape
        cls_loss = F.cross_entropy(
            cls_logits.view(B * Q, C),
            gt_labels.view(B * Q),
        )
        box_loss = F.smooth_l1_loss(s_out["box_preds"], batch["gt_boxes"])
        return cls_loss + box_loss
