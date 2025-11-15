#!/usr/bin/env python3

import argparse
import importlib.util
import torch

from models.student import BEVDet4DStudent
from utils.logger import get_logger
from utils.metrics import compute_detection_metrics


def parse_args():
    p = argparse.ArgumentParser(description="FG-KD synthetic evaluation")
    p.add_argument("--config", required=True, help="Config file (.py)")
    p.add_argument("--checkpoint", required=True, help="Path to student checkpoint")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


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
    logger = get_logger("eval")
    cfg = load_py_config(args.config)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    C, H, W = data_cfg["image_shape"]
    num_classes = data_cfg["num_classes"]
    num_queries = data_cfg["num_queries"]
    batch_size = data_cfg["batch_size"]

    student = BEVDet4DStudent(
        in_channels=C,
        bev_channels=model_cfg["bev_channels"],
        num_classes=num_classes,
        num_queries=num_queries,
        temporal_frames=model_cfg["temporal_frames"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    student.load_state_dict(ckpt["student"])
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
    logger.info("Synthetic evaluation metrics:")
    for k, v in metrics.items():
        logger.info(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
