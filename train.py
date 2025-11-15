#!/usr/bin/env python3

import argparse
import importlib.util
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from models.teacher import BEVFusionTeacher
from models.student import BEVDet4DStudent
from losses.fgkd_loss import FGKDLoss
from utils.logger import get_logger
from utils.metrics import compute_detection_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="FG-KD synthetic training")
    parser.add_argument("--config", required=True, help="Config file (.py)")
    parser.add_argument(
        "--launcher", default="none", choices=["none", "pytorch"], help="DDP launcher"
    )
    parser.add_argument("--local_rank", type=int, default=0)
    return parser.parse_args()


def load_py_config(path):
    spec = importlib.util.spec_from_file_location("cfg_module", path)
    cfg_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg_module)
    cfg = dict(
        data=cfg_module.data,
        model=cfg_module.model,
        loss=cfg_module.loss,
        training=cfg_module.training,
        optimizer=cfg_module.optimizer,
    )
    return cfg


def main():
    args = parse_args()
    logger = get_logger("train")

    cfg = load_py_config(args.config)

    # distributed setup
    if args.launcher == "pytorch":
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(args.local_rank)
        distributed = True
        logger.info(f"Using DDP launcher with backend={backend}, local_rank={args.local_rank}")
    else:
        distributed = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["training"]
    opt_cfg = cfg["optimizer"]

    C, H, W = data_cfg["image_shape"]
    num_classes = data_cfg["num_classes"]
    num_queries = data_cfg["num_queries"]

    # teacher and student
    teacher = BEVFusionTeacher(
        in_channels=C,
        bev_channels=model_cfg["bev_channels"] * 2,
        num_classes=num_classes,
        num_queries=num_queries,
    ).to(device)
    student = BEVDet4DStudent(
        in_channels=C,
        bev_channels=model_cfg["bev_channels"],
        num_classes=num_classes,
        num_queries=num_queries,
        temporal_frames=model_cfg["temporal_frames"],
    ).to(device)

    if distributed:
        teacher = DDP(teacher, device_ids=[args.local_rank] if device.type == "cuda" else None,
                      broadcast_buffers=False)
        student = DDP(student, device_ids=[args.local_rank] if device.type == "cuda" else None,
                      broadcast_buffers=False)

    loss_fn = FGKDLoss(
        feature_weight=loss_cfg["feature_weight"],
        cls_weight=loss_cfg["cls_weight"],
        box_weight=loss_cfg["box_weight"],
        depth_weight=loss_cfg["depth_weight"],
        fp_weight=loss_cfg["fp_weight"],
        gt_weight=loss_cfg["gt_weight"],
        temperature=loss_cfg["temperature"],
        alpha=loss_cfg["alpha"],
        beta=loss_cfg["beta"],
        gamma=loss_cfg["gamma"],
        f_min=loss_cfg["f_min"],
    )

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=opt_cfg["lr"],
        weight_decay=opt_cfg["weight_decay"],
    )

    epochs = train_cfg["epochs"]
    steps_per_epoch = data_cfg["num_steps_per_epoch"]
    batch_size = data_cfg["batch_size"]

    save_path = train_cfg["save_path"]
    if (not distributed) or (dist.get_rank() == 0):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

    best_nds = 0.0

    for epoch in range(epochs):
        teacher.eval()
        student.train()
        for step in range(steps_per_epoch):
            # synthetic batch
            images = torch.randn(batch_size, C, H, W, device=device)
            gt_labels = torch.randint(0, num_classes, (batch_size, num_queries), device=device)
            gt_boxes = torch.randn(batch_size, num_queries, 7, device=device)
            batch = {"images": images, "gt_labels": gt_labels, "gt_boxes": gt_boxes}

            with torch.no_grad():
                t_out = teacher(batch)
            s_out = student(batch)
            losses = loss_fn(s_out, t_out, batch)

            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()

            if (step + 1) % train_cfg["log_interval"] == 0:
                if (not distributed) or (dist.get_rank() == 0):
                    logger.info(
                        f"Epoch {epoch} Step {step+1}/{steps_per_epoch} "
                        f"total={losses['total'].item():.4f} "
                        f"feature={losses['feature'].item():.4f} "
                        f"cls={losses['cls'].item():.4f} "
                        f"box={losses['box'].item():.4f} "
                        f"fp={losses['fp'].item():.4f} "
                        f"gt={losses['gt'].item():.4f}"
                    )

        # synthetic "validation"
        student.eval()
        preds = []
        targets = []
        with torch.no_grad():
            for _ in range(data_cfg["num_eval_steps"]):
                images = torch.randn(batch_size, C, H, W, device=device)
                gt_labels = torch.randint(0, num_classes, (batch_size, num_queries), device=device)
                gt_boxes = torch.randn(batch_size, num_queries, 7, device=device)
                batch = {"images": images, "gt_labels": gt_labels, "gt_boxes": gt_boxes}
                out = student(batch)
                preds.append(out)
                targets.append(batch)

        metrics = compute_detection_metrics(preds, targets)
        nds = metrics["NDS"]

        if (not distributed) or (dist.get_rank() == 0):
            logger.info(
                f"Epoch {epoch}: synthetic eval -> "
                + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items())
            )
            if nds > best_nds:
                best_nds = nds
                logger.info(f"New best NDS={best_nds:.3f}, saving to {save_path}")
                torch.save({"student": student.state_dict(), "config": cfg}, save_path)

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
