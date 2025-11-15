# Feedback-Guided Knowledge Distillation (FG-KD)

This repository provides a **clean, minimal, framework-focused implementation**
of a **Feedback-Guided Knowledge Distillation (FG-KD)** setup for 3D detection
in BEV-like representations.

The goal of this repo is **not** dataset or benchmark reproducibility, but to
show clearly **how the framework is structured**:

- a **teacher** model operating in BEV space,
- a **student** model with temporal aggregation,
- a **feedback-guided distillation loss** that combines
  feature-level, classification, box, false-positive and ground-truth terms,
- a **distributed training entry point** in the style of MMDetection3D:
  `tools/dist_train.sh projects/configs/fgkd.py 8`.

All training in this reference code uses **synthetic inputs** with the right
shapes. You can replace the synthetic batch generation in `train.py` with your
own data pipeline when integrating into a larger codebase.

---

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Python ≥ 3.9 and PyTorch ≥ 2.0 are recommended.

---

## Training

### Single GPU (synthetic demo)

```bash
python train.py --config projects/configs/fgkd.py
```

### Multi-GPU (DistributedDataParallel, MMDet-style)

```bash
./tools/dist_train.sh projects/configs/fgkd.py 8
```

This uses PyTorch's distributed launcher with `--nproc_per_node=8` and expects
that GPUs are available.

---

## Code layout

- `projects/configs/fgkd.py` – Python config with
  `data`, `model`, `loss`, `training`, `optimizer` dicts.
- `models/teacher.py` – `BEVFusionTeacher`, a simple BEV-style teacher.
- `models/student.py` – `BEVDet4DStudent`, a temporal student.
- `models/backbones/` – lightweight backbones (Swin-style, Voxel-style).
- `models/heads/` – BEV encoder + detection head.
- `losses/fgkd_loss.py` – implementation of the FG-KD loss.
- `losses/feedback_maps.py` – feedback map computation.
- `utils/logger.py`, `utils/metrics.py` – logging and placeholder metrics.
- `train.py` – synthetic training loop using the FG-KD framework.
- `evaluate.py` – synthetic evaluation loop.
- `demo.py` – one-shot forward pass + loss print.

This is intended as a **readable reference** that you can link from a paper or
presentation when you want to show the structure of the FG-KD framework.
