#!/usr/bin/env python3

"""Example script that precomputes teacher outputs on synthetic batches.

This shows how teacher features/logits could be cached offline in a real
pipeline. Here we only run a few synthetic iterations and save them.
"""

import os
import argparse
import torch

from models.teacher import BEVFusionTeacher


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_batches", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_queries", type=int, default=50)
    p.add_argument("--num_classes", type=int, default=10)
    p.add_argument("--image_shape", type=int, nargs=3, default=(3, 256, 704))
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    C, H, W = args.image_shape
    teacher = BEVFusionTeacher(
        in_channels=C,
        bev_channels=128,
        num_classes=args.num_classes,
        num_queries=args.num_queries,
    ).to(device)
    teacher.eval()

    with torch.no_grad():
        for i in range(args.num_batches):
            images = torch.randn(args.batch_size, C, H, W, device=device)
            batch = {
                "images": images,
                "gt_labels": torch.randint(
                    0, args.num_classes, (args.batch_size, args.num_queries), device=device
                ),
                "gt_boxes": torch.randn(args.batch_size, args.num_queries, 7, device=device),
            }
            out = teacher(batch)
            save_obj = {
                "cls_logits": out["cls_logits"].cpu(),
                "box_preds": out["box_preds"].cpu(),
            }
            torch.save(save_obj, os.path.join(args.out_dir, f"teacher_batch_{i:04d}.pt"))
            print(f"Saved synthetic teacher batch {i}")

if __name__ == "__main__":
    main()
