"""Runs the recognition beside the GUI."""
import time

from PySide6.QtCore import QThread, Signal

from common.rate_meter import RateMeter
from vision.belt_vision import BeltVision
from vision.camera_guard import CameraGuard

PERIOD_S = 0.2          # at most 5 detections per second, leaves the CPU to the rest of the panel
GUARD_S = 3.0           # the camera position is checked this often
MAX_ERRORS = 5          # this many pictures in a row fail = give up; a single bad picture is only skipped


class VisionThread(QThread):
    """Runs the detector on the newest frame of `source` (a CameraThread); idles while source is None.
    Started once and kept: loading torch takes seconds."""
    loaded = Signal()
    parts_ready = Signal(object, float)  # [Part], processing time in s
    box_ready = Signal(object, float)    # Box or None, capture time; emitted right before parts_ready
    camera_checked = Signal(str, float, bool)  # problem or "", shift in px since the calibration, newly corrected
    skipped = Signal(str)                # one picture failed
    failed = Signal(str)                 # the thread ends

    def __init__(self):
        super().__init__()
        self.source = None
        self.calib_id = None    # set before `loaded`: the belt homography as JSON
        self.belt_px = None     # set before `loaded`: middle of the belt on the picture
        self.running = True
        self.rate = RateMeter()

    def stop(self):
        self.running = False
        self.wait(20000)  # may still be importing torch

    def load_guard(self, frame) -> CameraGuard:
        """After a new belt calibration the camera stands where it should: that picture becomes the reference."""
        try:
            return CameraGuard(self.calib_id)
        except RuntimeError:
            CameraGuard.save(frame, self.calib_id)
            return CameraGuard(self.calib_id)

    def run(self):
        try:
            vision = BeltVision()
            self.calib_id = vision.calib_id
            x, y, w, h = vision.roi
            self.belt_px = (x + w / 2, y + h / 2)
            self.loaded.emit()
            last_source, last_t, errors = None, 0.0, 0
            guard, guard_at = None, 0.0
            while self.running:
                source = self.source
                frame, t = source.full_frame if source else (None, 0.0)
                if source is not last_source:
                    vision.reset()
                    self.rate.reset()
                    guard_at = 0.0
                    last_source = source
                if frame is None or t - last_t < PERIOD_S:
                    self.msleep(10)
                    continue
                last_t = t
                t0 = time.perf_counter()
                if t >= guard_at:
                    if guard is None:
                        guard = self.load_guard(source.raw_frame)
                    source.correction, problem, new = guard.update(source.raw_frame)
                    guard_at = t + (GUARD_S if not guard.looks and not problem else 0.0)
                    if self.source is source:
                        self.camera_checked.emit(problem, guard.shift, new)
                    if new:
                        last_t = time.monotonic() + 0.1     # pictures from before the correction do not count
                    if new or source.correction is None:
                        continue
                    t0 = time.perf_counter()
                try:
                    parts = vision.detect(frame, t)
                    box = vision.box_tracker.update(frame)
                except Exception as exc:
                    errors += 1
                    if errors >= MAX_ERRORS:
                        raise
                    if errors == 1:
                        self.skipped.emit(f"{type(exc).__name__}: {exc}")
                    continue  # nothing is reported, so the automatic cycle does not use an old position
                errors = 0
                self.rate.tick(time.perf_counter() - t0)
                source.overlay = (t, parts, box)
                if self.source is source:  # not switched off meanwhile
                    self.box_ready.emit(box, t)
                    self.parts_ready.emit(parts, time.perf_counter() - t0)
        except (Exception, SystemExit) as exc:  # the AI scripts use SystemExit for some errors
            self.failed.emit(f"{type(exc).__name__}: {exc}")
