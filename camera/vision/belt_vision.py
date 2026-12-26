"""Finds parts on the conveyor in the frames of the control panel's camera. Display only: nothing here
moves the robot or touches the PLC.

The U-Net, the tracker and the belt calibration are the ones in the AI_ROBOT project (AI_DIR). They are
loaded from there and never modified, so a new training or calibration is used after restarting the panel.

Coordinates are in the BELT frame of calib_bang_tai.py (mm): origin = centre of marker ID0, X from ID0 to
ID1, Y towards ID2-ID3. They are NOT robot coordinates: placing/belt_map.py converts them.
"""
import importlib.util
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from vision.box_vision import BoxTracker
from vision.dot_finder import DotFinder
from vision.part import Part

AI_DIR = Path(__file__).resolve().parents[2] / "AI_ROBOT"     # copy that comes with the GitHub repository
if not AI_DIR.is_dir():
    AI_DIR = Path.home() / "OneDrive" / "Dokumen" / "do_an_robot" / "AI_ROBOT"      # the PC on which it is trained
TORCH_THREADS = 6       # about 85 ms per frame on the i5-12500H
SEEN_MIN = 3            # a part is shown after this many frames, hides one-frame false detections
SPEED_WINDOW_S = 0.8    # belt speed of a part is measured over this time


class BeltVision:
    def __init__(self):
        folder = AI_DIR / "nhan_dien_vat_bang_tai"
        script = folder / "Write 4_nhan_dien.py"
        if not script.exists():
            raise RuntimeError(f"Không thấy chương trình nhận diện: {script}")
        spec = importlib.util.spec_from_file_location("belt_live", script)
        self.live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.live)  # its main() is not run
        self.live.torch.set_num_threads(TORCH_THREADS)
        self.w3 = self.live.w3
        self.net = self.w3.w2.nap_mang()
        info = json.loads(self.w3.FILE_TT.read_text())
        self.threshold, self.net_size = info["nguong"], tuple(info["kich_thuoc"])
        self.roi = [int(v) for v in json.loads(self.live.FILE_VUNG.read_text())]  # belt: x, y, w, h
        self.calib = self.live.calib_bang_tai.Calib()  # RuntimeError when the belt is not calibrated
        self.hc = self.calib.hc()
        self.calib_id = json.dumps(self.calib.d["H"])  # changes when the belt is calibrated again
        self.arm = self.live.robot_chuyen_dong.nap()   # finds the gripper, so the arm is not taken for a part
        self.dots = DotFinder()
        self.reset()

    def reset(self):
        self.tracker = self.live.TheoDoi()
        self.history = {}  # part id -> deque of (t, x, y)
        self.box_tracker = BoxTracker()

    def detect(self, frame, t: float):
        """frame: full BGR camera frame, t: capture time (s). Returns [Part]."""
        size = [frame.shape[1], frame.shape[0]]
        if self.calib.d.get("size", size) != size:
            raise RuntimeError(f"Ảnh camera {size[0]}x{size[1]} khác lúc calib {self.calib.d['size']}")
        x, y, w, h = self.roi
        img = frame[y:y + h, x:x + w]
        if img.shape[:2] != (h, w):
            raise RuntimeError("Vùng băng tải (vung.json) nằm ngoài ảnh camera")
        if (w, h) != self.net_size:
            img = cv2.resize(img, self.net_size)
        prob = self.w3.xac_suat(self.net, img)
        found = self.w3.phat_hien(self.net, img, self.threshold, prob)
        scale = np.array([w / self.net_size[0], h / self.net_size[1]])
        for d in found:
            d["dot"] = self.dots.find(frame, d["goc4"] * scale + (x, y))
        if self.arm:
            self.arm.cap_nhat(frame, self.roi, t)
            self.arm.dat_robot_bang(prob.argmax(0), self.roi, frame.shape[:2])
            # The gripper network sometimes takes a part for the gripper; the arm has no white dot.
            found = [d for d in found if d["dot"] or not self.arm.la_tay(d["goc4"] * scale + (x, y))]

        parts = []
        for tr in self.tracker.cap_nhat([d["box"] for d in found], img.shape[:2]):
            if tr.mat != 0 or tr.thay < SEEN_MIN:
                continue
            d = min(found, key=lambda d: np.hypot(d["tam"][0] - tr.s[0], d["tam"][1] - tr.s[1]), default=None)
            if d is None or np.hypot(d["tam"][0] - tr.s[0], d["tam"][1] - tr.s[1]) >= 25:
                continue
            corners = d["goc4"] * scale + (x, y)
            (cx, cy), angle, length, width = self.live.do_vat(corners, self.hc)
            dot = d["dot"]
            x_mm, y_mm = self.live.hieu_chuan.pixel_sang_mm(*dot, self.hc) if dot else (float("nan"),) * 2
            parts.append(Part(tr.id, x_mm, y_mm, angle, float(length), float(width),
                              self.live.xep_thung.khop_loai(length, width) or "", d["tin_cay"],
                              self.speed(tr.id, t, cx, cy), corners, dot))
        alive = {tr.id for tr in self.tracker.ds}
        self.history = {i: v for i, v in self.history.items() if i in alive}
        return parts

    def speed(self, part_id, t, x, y) -> float:
        hist = self.history.setdefault(part_id, deque())
        hist.append((t, x, y))
        while t - hist[0][0] > SPEED_WINDOW_S:
            hist.popleft()
        dt = t - hist[0][0]
        if dt < SPEED_WINDOW_S / 2:
            return float("nan")
        return float(np.hypot(x - hist[0][1], y - hist[0][2]) / dt)
