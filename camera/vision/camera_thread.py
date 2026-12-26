"""Live picture of the camera."""
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from common.rate_meter import RateMeter
from vision.camera_device import CameraDevice
from vision.camera_rate import ExposureControl
from vision.overlay import Overlay

CAM_WIDTH, CAM_HEIGHT, CAM_FPS = 1280, 720, 30  # lighter than 1080p for a live preview
BLACK_S = 2.0       # the BRIO sometimes hangs and sends only zeros (seen 2026-12-25): open it again after this time


class CameraThread(QThread):
    """Grabs frames in the background so serial/robot control in the GUI thread never stalls."""
    frame_ready = Signal(QImage)
    info = Signal(str)
    failed = Signal(str)

    def __init__(self, index: int, roi=None):
        super().__init__()
        self.index = index
        self.running = True
        self.rate = RateMeter()
        self.roi = roi          # (x0, y0, x1, y1) fractions, or None = full frame; may change live
        self.last_frame = None  # newest BGR frame AFTER cropping (numpy), used for snapshots
        self.full_frame = (None, 0.0)  # newest uncropped frame + capture time, for VisionThread
        self.raw_frame = None           # the same without `correction`
        self.correction = None          # homography from CameraGuard: the camera was pushed, None = not known
        self.overlay = (0.0, [], None)       # capture time, parts, box; written by VisionThread
        self.belt_map = None           # BeltMap: labels show robot coordinates
        self.box_cells, self.box_title = [], "HOP"  # drawn with the box, see Overlay.draw_box()

    @staticmethod
    def crop(frame, roi):
        if not roi:
            return frame
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(roi, (w, h, w, h)))
        x0, x1 = max(0, min(x0, x1)), min(w, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(h, max(y0, y1))
        return frame[y0:y1, x0:x1] if x1 - x0 > 10 and y1 - y0 > 10 else frame

    def stop(self):
        self.running = False
        self.wait(3000)

    def run(self):
        try:
            cap = CameraDevice.open(self.index, CAM_WIDTH, CAM_HEIGHT, CAM_FPS)
        except Exception as exc:  # cv2 / DirectShow errors
            self.failed.emit(str(exc))
            return
        fails, count, t0 = 0, 0, time.perf_counter()
        black_since = None
        exposure, sent_as = ExposureControl(cap), CameraDevice.picture_format(cap)
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails > 30:
                        self.failed.emit("Mất tín hiệu camera")
                        break
                    continue
                fails = 0
                now, t_work = time.monotonic(), time.perf_counter()
                if not frame[::16, ::16].any():     # even a dark room gives some noise. Not passed on: no picture, no robot
                    black_since = black_since or now
                    if now - black_since > BLACK_S:
                        self.info.emit(f"Camera {self.index}: hình đen, đang mở lại")
                        exposure.restore()
                        cap.release()
                        try:
                            cap = CameraDevice.open(self.index, CAM_WIDTH, CAM_HEIGHT, CAM_FPS)
                        except Exception as exc:
                            self.failed.emit(str(exc))
                            return
                        exposure, black_since = ExposureControl(cap), None
                    continue
                black_since = None
                exposure.update(frame, now)
                self.raw_frame, H = frame, self.correction
                if H is not None:
                    frame = cv2.warpPerspective(frame, H, frame.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                self.full_frame = (frame, now)  # cap.read() returns a new array, nobody writes to this one
                roi = self.roi
                self.last_frame = np.ascontiguousarray(self.crop(frame, roi))
                t_parts, parts, box = self.overlay
                if (parts or box) and now - t_parts < Overlay.MAX_AGE_S:
                    frame = frame.copy()
                    Overlay.draw_parts(frame, parts, self.belt_map)
                    if box:
                        Overlay.draw_box(frame, box, self.box_cells, self.box_title)
                rgb = cv2.cvtColor(np.ascontiguousarray(self.crop(frame, roi)), cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                self.frame_ready.emit(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
                self.rate.tick(time.perf_counter() - t_work)
                count += 1
                dt = time.perf_counter() - t0
                if dt >= 1.0:
                    self.info.emit(f"Camera {self.index}: {w}x{h}  {count / dt:.1f} FPS {sent_as}".rstrip()
                                   + (f"  ({exposure.text})" if exposure.text else ""))
                    count, t0 = 0, time.perf_counter()
        finally:
            exposure.restore()
            cap.release()
