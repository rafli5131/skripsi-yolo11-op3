import csv
import json
import time

import cv2
import numpy as np
import pytest

from yolo11_op3_vision.video_evidence import VideoEvidence


def test_recording_has_readable_annotated_frames_and_timestamps(tmp_path):
    path = tmp_path / 'detections.avi'
    recorder = VideoEvidence(path, fps=100)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    detections = [{'class_id': 0, 'class_name': 'ball', 'confidence': .9,
                   'x1': 15, 'y1': 35, 'x2': 90, 'y2': 90}]
    for _ in range(4):
        recorder.submit(frame, detections, '2026-01-01T00:00:00+00:00')
        time.sleep(.02)
    result = recorder.close()
    assert result['complete'] and result['written_frames'] == 4
    assert not frame.any(), 'drawing must not mutate the detector frame'
    capture = cv2.VideoCapture(str(path))
    ok, decoded = capture.read()
    capture.release()
    assert ok and decoded.any()
    with path.with_suffix('.timestamps.csv').open() as stream:
        assert len(list(csv.DictReader(stream))) == result['written_frames']
    assert json.loads(path.with_suffix('.video.json').read_text())['complete']
    with pytest.raises(FileExistsError):
        VideoEvidence(path)


def test_empty_recording_is_reported_as_incomplete(tmp_path):
    recorder = VideoEvidence(tmp_path / 'empty.avi')
    result = recorder.close()
    assert not result['complete']
    assert result['written_frames'] == 0
    assert result['error']
