"""Class-specific detection confidence thresholds."""
import numpy as np

GOAL_CLASS_ID = 1
DEFAULT_GOAL_CONFIDENCE = 0.20


def confidence_mask(class_ids, scores, confidence, goal_confidence):
    """Keep gawang at its threshold and every other class at the general threshold."""
    return np.asarray(scores) >= np.where(
        np.asarray(class_ids) == GOAL_CLASS_ID, goal_confidence, confidence
    )
