# Minimal FG-KD configuration in Python format.

data = dict(
    batch_size=4,
    num_steps_per_epoch=50,
    num_eval_steps=20,
    num_queries=50,
    num_classes=10,
    image_shape=(3, 256, 704),
)

model = dict(
    bev_channels=64,
    temporal_frames=3,
)

loss = dict(
    feature_weight=1.0,
    cls_weight=1.0,
    box_weight=2.0,
    depth_weight=0.0,
    fp_weight=0.5,
    gt_weight=1.0,
    temperature=3.0,
    alpha=1.0,
    beta=1.0,
    gamma=0.5,
    f_min=0.2,
)

training = dict(
    epochs=12,
    log_interval=10,
    save_path="work_dirs/fgkd_student.pth",
)

optimizer = dict(
    lr=2e-4,
    weight_decay=0.01,
)
