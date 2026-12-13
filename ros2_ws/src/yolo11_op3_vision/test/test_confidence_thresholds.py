import numpy as np
import pytest

from yolo11_op3_vision.detector import postprocess as ros_postprocess
from yolo11_op3_vision.thresholds import confidence_mask
from scripts.deployment.benchmark_op3 import postprocess as standalone_postprocess


def test_class_threshold_mask_and_overrides():
    classes = np.array([0, 0, 1, 1, 2, 2])
    scores = np.array([.21, .26, .19, .21, .21, .26])
    assert confidence_mask(classes, scores, .25, .20).tolist() == [False, True, False, True, False, True]
    assert confidence_mask(classes, scores, .30, .22).tolist() == [False] * 6


@pytest.mark.parametrize('postprocess', [ros_postprocess, standalone_postprocess])
def test_postprocessing_keeps_low_confidence_goal_only(postprocess):
    # The seven output channels are xywh + ball/gawang/robot scores.
    predictions = np.zeros((1, 7, 8), dtype=np.float32)
    classes = [0, 0, 1, 1, 1, 2, 2, 0]
    scores = [.21, .26, .19, .20, .21, .21, .26, .0]
    for index, (class_id, score) in enumerate(zip(classes, scores)):
        predictions[0, :4, index] = [35 + index * 70, 100, 20, 20]
        predictions[0, 4 + class_id, index] = score
    detections = postprocess(predictions, (640, 640), (1., 0, 0), .25, .45, .20)
    by_class = {name: sorted(round(item['confidence'], 2) for item in detections if item['class_name'] == name)
                for name in ('ball', 'gawang', 'robot')}
    assert by_class == {'ball': [.26], 'gawang': [.20, .21], 'robot': [.26]}
