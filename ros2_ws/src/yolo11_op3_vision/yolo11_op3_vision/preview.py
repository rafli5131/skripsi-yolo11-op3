"""Show sampled annotated frames in a separate process for slow SSH X11 links."""
from __future__ import annotations

import multiprocessing as mp
from queue import Empty, Full
import time


def _show_frames(frames, stop_requested):
    import cv2

    title = 'OP3 detection preview - q or Esc stops the test'
    try:
        while not stop_requested.is_set():
            try:
                frame, detections = frames.get(timeout=.1)
            except Empty:
                if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                    stop_requested.set()
                continue
            for item in detections:
                x1, y1, x2, y2 = (int(round(item[k])) for k in ('x1', 'y1', 'x2', 'y2'))
                color = ((50, 220, 50), (0, 180, 255), (255, 100, 40))[int(item['class_id']) % 3]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{item['class_name']} {item['confidence']:.2f}",
                            (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
            cv2.imshow(title, frame)
            if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                stop_requested.set()
    finally:
        cv2.destroyAllWindows()


class PreviewWindow:
    def __init__(self, fps=5.0):
        context = mp.get_context('spawn')
        self.frames = context.Queue(maxsize=1)
        self.stop_requested = context.Event()
        self.process = context.Process(target=_show_frames, args=(self.frames, self.stop_requested), daemon=True)
        self.process.start()
        self.interval = 1.0 / fps
        self.next_frame = 0.0

    def submit(self, frame, detections):
        if not self.process.is_alive():
            raise RuntimeError(f'Preview process exited ({self.process.exitcode}); check X11 forwarding')
        now = time.monotonic()
        if now < self.next_frame:
            return
        self.next_frame = now + self.interval
        try:
            self.frames.put_nowait((frame.copy(), [dict(item) for item in detections]))
        except Full:
            pass

    def close(self):
        self.stop_requested.set()
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=3)
        self.frames.cancel_join_thread()
        self.frames.close()
