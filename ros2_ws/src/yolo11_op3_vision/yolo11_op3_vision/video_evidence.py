"""Bounded, asynchronous annotated video recording for camera experiments."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Full, Queue
import threading
import time

import cv2


class VideoEvidence:
    def __init__(self, path: Path, fps: float = 10.0):
        self.path = Path(path).expanduser().resolve()
        if fps <= 0 or self.path.suffix.lower() != '.avi':
            raise ValueError('Video requires a positive FPS and an .avi path')
        self.fps = fps
        self.csv_path = self.path.with_suffix('.timestamps.csv')
        self.metadata_path = self.path.with_suffix('.video.json')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for path in (self.path, self.csv_path, self.metadata_path):
            if path.exists():
                raise FileExistsError(f'Refusing to overwrite video evidence: {path}')
        # Reserve the paths before starting a worker; never overwrite older evidence.
        self.path.open('xb').close()
        self.csv_file = self.csv_path.open('x', newline='', encoding='utf-8')
        self.queue = Queue(maxsize=8)
        self.next_sample = 0.0
        self.submitted = self.written = self.dropped = 0
        self.error = None
        self.closed = False
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.thread = threading.Thread(target=self._write, name='video-evidence', daemon=True)
        self.thread.start()

    def submit(self, frame, detections, timestamp=None):
        if self.closed or self.error:
            return
        now = time.monotonic()
        if now < self.next_sample:
            return
        interval = 1.0 / self.fps
        if not self.next_sample or now - self.next_sample >= interval:
            self.next_sample = now + interval
        else:
            self.next_sample += interval
        timestamp = timestamp or datetime.now(timezone.utc).isoformat()
        try:
            self.queue.put_nowait((frame.copy(), [dict(item) for item in detections], timestamp))
            self.submitted += 1
        except Full:
            self.dropped += 1

    def _write(self):
        writer = None
        size = None
        table = csv.writer(self.csv_file)
        table.writerow(('video_frame', 'timestamp_utc'))
        try:
            while True:
                item = self.queue.get()
                if item is None:
                    break
                frame, detections, stamp = item
                height, width = frame.shape[:2]
                if writer is None:
                    size = (width, height)
                    writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'MJPG'), self.fps, size)
                    if not writer.isOpened():
                        raise RuntimeError(f'Cannot open MJPG video writer: {self.path}')
                if (width, height) != size:
                    raise RuntimeError('Camera resolution changed while recording')
                for detection in detections:
                    x1, y1, x2, y2 = (int(round(detection[k])) for k in ('x1', 'y1', 'x2', 'y2'))
                    color = ((50, 220, 50), (0, 180, 255), (255, 100, 40))[int(detection['class_id']) % 3]
                    label = f"{detection['class_name']} {detection['confidence']:.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
                cv2.putText(frame, stamp, (8, height - 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
                writer.write(frame)
                self.written += 1
                table.writerow((self.written, stamp))
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
        finally:
            if writer is not None:
                writer.release()
            self.csv_file.close()

    def close(self):
        if self.closed:
            return self.result
        self.closed = True
        # The worker may have stopped after an error while the queue is full.
        while self.thread.is_alive():
            try:
                self.queue.put(None, timeout=.2)
                break
            except Full:
                continue
        self.thread.join()
        valid = False
        if self.written and not self.error and self.path.exists() and self.path.stat().st_size:
            capture = cv2.VideoCapture(str(self.path))
            valid, _ = capture.read()
            capture.release()
        if not valid and not self.error:
            self.error = 'Video contains no readable frames'
        self.result = {
            'path': str(self.path), 'timestamps_csv': str(self.csv_path),
            'started_at_utc': self.started_at, 'ended_at_utc': datetime.now(timezone.utc).isoformat(),
            'playback_fps': self.fps, 'submitted_frames': self.submitted,
            'written_frames': self.written, 'queue_dropped_frames': self.dropped,
            'complete': bool(valid and not self.error), 'error': self.error,
            'note': 'Sampled frames; use timestamps for actual timing. Recording adds workload.',
        }
        with self.metadata_path.open('x', encoding='utf-8') as stream:
            json.dump(self.result, stream, indent=2)
            stream.write('\n')
        return self.result
