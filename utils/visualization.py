from typing import Dict
import torch
import matplotlib.pyplot as plt


def visualize_bev(bev_features: Dict[str, torch.Tensor], scale: str = "s1") -> None:
    """Simple visualisation helper for BEV feature maps.

    This is never called in the training script by default, but can be handy
    to inspect intermediate BEV features during debugging.
    """

    if scale not in bev_features:
        raise ValueError(f"Scale {scale} not found in bev_features.")
    feat = bev_features[scale]
    img = feat[0, 0].detach().cpu().numpy()
    plt.imshow(img, cmap="viridis")
    plt.title(f"BEV features ({scale})")
    plt.colorbar()
    plt.show()
