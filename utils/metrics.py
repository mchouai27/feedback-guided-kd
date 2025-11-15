from typing import Dict, List


def compute_detection_metrics(preds: List[Dict], targets: List[Dict]) -> Dict[str, float]:
    """Placeholder metrics for demonstration.

    In a real system you would replace this with proper nuScenes / KITTI
    evaluation. Here we just return fixed values to show the interface.
    """

    return {
        "NDS": 0.50,
        "mAP": 0.40,
        "mATE": 0.60,
        "mASE": 0.30,
        "mAOE": 0.50,
        "mAVE": 0.40,
        "mAAE": 0.20,
    }
