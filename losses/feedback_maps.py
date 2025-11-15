from typing import Dict
import torch
import torch.nn.functional as F


def _normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if x.numel() == 0:
        return x
    x_min = x.min()
    x_max = x.max()
    if (x_max - x_min) < eps:
        return torch.zeros_like(x)
    return (x - x_min) / (x_max - x_min)


def generate_feedback_maps(
    student_outputs: Dict,
    teacher_outputs: Dict,
    alpha: float,
    beta: float,
    gamma: float,
    f_min: float,
) -> Dict[str, torch.Tensor]:
    """Compute feedback maps based on spatial classification and box errors.

    We operate at the query level:
    - cls error: KL divergence between teacher and student posteriors
    - box error: L1 distance between teacher and student boxes

    The final feedback weight is:
        F = gamma * normalize(alpha * E_cls + beta * E_box)
    and is clamped from below by f_min.
    """

    s_logits = student_outputs["cls_logits"]  # (B, Q, C)
    t_logits = teacher_outputs["cls_logits"]  # (B, Q, C)

    # classification error per query
    s_logp = F.log_softmax(s_logits, dim=-1)
    t_p = F.softmax(t_logits, dim=-1)
    cls_err = F.kl_div(s_logp, t_p, reduction="none").mean(dim=-1, keepdim=True)  # (B, Q, 1)

    # geometric error per query
    s_boxes = student_outputs["box_preds"]  # (B, Q, 7)
    t_boxes = teacher_outputs["box_preds"]  # (B, Q, 7)
    box_err = torch.abs(s_boxes - t_boxes.detach()).mean(dim=-1, keepdim=True)  # (B, Q, 1)

    spatial_err = alpha * cls_err + beta * box_err
    spatial_err = _normalize(spatial_err)

    feedback = gamma * spatial_err
    feedback = feedback.clamp(min=f_min)

    # reshape to match BEV feature weighting convention (B, 1, Q, 1)
    B, Q, _ = feedback.shape
    feedback_bev = feedback.view(B, 1, Q, 1).detach()

    return {"s1": feedback_bev}
