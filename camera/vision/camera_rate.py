"""Keeps the camera at 30 pictures per second.

Needed only in weak light, when the automatic exposure leaves the shutter open for longer than 1/30 s. (10 FPS in
normal light means YUY2 instead of MJPG, see CameraDevice.open.) Then the shutter is fixed at 1/32 s and the brightness is restored
with the gain. When even the highest gain stays too dark for the part detection, automatic exposure returns.
"""
import cv2
import numpy as np

WANT_FPS = 27.0             # slower than this = the exposure is the limit
MEASURE_S = 1.5             # one speed measurement; the first pictures after a change are not counted
SETTLE_S = 0.6
SHUTTERS = (-5, -6)         # DirectShow: 2^-5 s = 31 ms, then 16 ms if that is still too slow
GAIN_EVERY_S = 0.3
GAIN_MAX, GAIN_STEP = 255.0, 70.0
SAME_LIGHT = 0.06           # brightness error that is left alone
DARK, DARK_S = 0.65, 4.0    # darker than this share of the normal picture for this long = too little light


class ExposureControl:
    """Call update() with every picture. `text` is for the operator."""

    def __init__(self, cap):
        self.cap, self.text = cap, "đang đo tốc độ"
        self.mode, self.level = "auto", 0       # "auto" -> "manual" | "done" (nothing to do / given up)
        self.target = None                      # brightness of the automatic picture
        self.gain, self.gain_at, self.dark_since = 0.0, 0.0, None
        self.restart(None)

    def restart(self, now):
        self.begin, self.count, self.light = now, 0, []

    def update(self, frame, now):
        if self.mode == "done":
            return
        if self.begin is None:
            self.begin = now
        light = float(np.mean(frame[::16, ::16]))
        if self.mode == "manual":
            self.keep_light(light, now)
            if self.mode == "done":
                return
        if now - self.begin < SETTLE_S:
            return
        if not self.count:
            self.first = now
        self.count += 1
        self.light.append(light)
        if now - self.first < MEASURE_S:
            return
        fps = (self.count - 1) / (now - self.first)
        if self.mode == "auto":
            self.target = float(np.median(self.light))
            if fps >= WANT_FPS:
                self.mode, self.text = "done", ""
            else:
                self.gain = max(self.cap.get(cv2.CAP_PROP_GAIN), 0.0)
                self.set_shutter(now)
        elif fps < WANT_FPS and self.level + 1 < len(SHUTTERS):
            self.level += 1
            self.set_shutter(now)
        else:
            self.text = "" if fps >= WANT_FPS else "camera / cổng USB không đạt 30 FPS"
            self.restart(now)

    def set_shutter(self, now):
        self.mode, self.text = "manual", "đang chỉnh sáng"
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        self.cap.set(cv2.CAP_PROP_EXPOSURE, SHUTTERS[self.level])
        self.cap.set(cv2.CAP_PROP_GAIN, self.gain)
        self.gain_at = now
        self.restart(now)

    def keep_light(self, light, now):
        if now - self.gain_at < GAIN_EVERY_S:
            return
        self.gain_at = now
        error = 1.0 - light / max(self.target, 1.0)
        gain = float(np.clip(self.gain + GAIN_STEP * error, 0.0, GAIN_MAX))
        if abs(error) > SAME_LIGHT and round(gain) != round(self.gain):
            self.cap.set(cv2.CAP_PROP_GAIN, round(gain))
            self.gain = gain
        if self.gain < GAIN_MAX - 1 or light > DARK * self.target:
            self.dark_since = None
        elif self.dark_since is None:
            self.dark_since = now
        elif now - self.dark_since > DARK_S:
            self.restore()
            self.mode, self.text = "done", "THIẾU SÁNG: bật thêm đèn rồi tắt / bật lại camera để có 30 FPS"

    def restore(self):
        """The camera remembers manual settings after closing: give other programs the automatic mode back."""
        if self.mode == "manual":
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
