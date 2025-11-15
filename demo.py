#!/usr/bin/env python3

import torch

from models.teacher import BEVFusionTeacher
from models.student import BEVDet4DStudent
from losses.fgkd_loss import FGKDLoss


if __name__ == "__main__":
    C, H, W = 3, 256, 704
    num_classes = 10
    num_queries = 50
    batch_size = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher = BEVFusionTeacher(
        in_channels=C,
        bev_channels=128,
        num_classes=num_classes,
        num_queries=num_queries,
    ).to(device)
    student = BEVDet4DStudent(
        in_channels=C,
        bev_channels=64,
        num_classes=num_classes,
        num_queries=num_queries,
        temporal_frames=3,
    ).to(device)
    loss_fn = FGKDLoss().to(device)

    images = torch.randn(batch_size, C, H, W, device=device)
    gt_labels = torch.randint(0, num_classes, (batch_size, num_queries), device=device)
    gt_boxes = torch.randn(batch_size, num_queries, 7, device=device)

    batch = {"images": images, "gt_labels": gt_labels, "gt_boxes": gt_boxes}

    with torch.no_grad():
        t_out = teacher(batch)
    s_out = student(batch)
    losses = loss_fn(s_out, t_out, batch)

    print("FG-KD loss components (synthetic demo):")
    for k, v in losses.items():
        print(f"{k:>8s}: {float(v):.4f}")
