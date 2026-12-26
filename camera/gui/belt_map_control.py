"""Measures the pairs camera position / robot position and solves the belt map."""
import time

import numpy as np
from PySide6.QtWidgets import QMessageBox

from gui.controller import Controller, MAP_REPLY_S, MAP_SAMPLES
from placing.belt_map import BeltMap, BeltMapFile


class BeltMapControl(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.file = BeltMapFile(self.arm)
        self.calib, self.pairs = self.file.load()
        self.map = None  # BeltMap, None = not available
        self.cam_point = None  # belt x, y taken with button 1, waiting for button 2
        self.wait_until = 0.0  # button 2: the next [XYZ] before this time belongs to it

    def wire(self):
        u = self.ui
        u.btnMapCam.clicked.connect(self.on_camera)
        u.btnMapRobot.clicked.connect(self.on_robot)
        u.btnMapDel.clicked.connect(self.on_delete)
        u.btnMapClear.clicked.connect(self.on_clear)

    def refresh(self):
        """Solves the map again and shows the pairs."""
        u, self.map = self.ui, None
        text, colour = "", "#bf5500"
        try:
            if self.pairs and self.panel.vision.ready and self.calib != self.panel.vision.thread.calib_id:
                raise ValueError("Băng tải đã được calib lại sau khi lấy các điểm này: bấm Xóa tất cả rồi lấy lại.")
            self.map = m = BeltMap.solve(self.pairs)
            text, colour = f"ĐÃ KHỚP, sai số lớn nhất {max(m.errors):.1f} mm", "#2e7d32"
            text += f", tỉ lệ {m.scale:.3f}"
        except ValueError as exc:
            text = f"CHƯA KHỚP: {exc}"
        u.listMap.clear()
        for i, (bx, by, rx, ry) in enumerate(self.pairs):
            u.listMap.addItem(f"{i + 1}: băng ({bx:6.1f},{by:6.1f}) robot ({rx:6.1f},{ry:6.1f})"
                              + (f" lệch {self.map.errors[i]:.1f}" if self.map else ""))
        u.lblMap.setText(text)
        u.lblMap.setStyleSheet(f"font-weight: bold; color: {colour};")
        if self.panel.camera.thread:
            self.panel.camera.thread.belt_map = self.map
        self.update_buttons()

    def update_buttons(self):
        u = self.ui
        u.btnMapCam.setEnabled(len(self.panel.vision.still_samples) == MAP_SAMPLES and self.panel.auto.state is None)
        u.btnMapRobot.setEnabled(self.cam_point is not None)
        u.btnMapRobot.setText("2. Lấy vị trí robot" if self.cam_point is None else
                              "2. Lấy vị trí robot cho vật ({:.0f}, {:.0f})".format(*self.cam_point))
        u.btnPartToSpins.setEnabled(self.map is not None and len(self.panel.vision.still_samples) == MAP_SAMPLES)

    def on_camera(self):
        if len(self.panel.vision.still_samples) < MAP_SAMPLES:
            return
        if self.pairs and self.calib != self.panel.vision.thread.calib_id:
            QMessageBox.warning(self.ui, "Khớp tọa độ", self.ui.lblMap.text())
            return
        self.cam_point = tuple(round(float(v), 2) for v in np.mean([s[1:] for s in self.panel.vision.still_samples], axis=0))
        self.calib = self.panel.vision.thread.calib_id
        self.log("Đã lấy vị trí vật trên băng: X={:.1f} Y={:.1f}. Giữ nguyên vật, đưa tâm đầu hút tới trên chấm trắng "
                 "rồi bấm nút 2".format(*self.cam_point))
        self.update_buttons()

    def on_robot(self):
        if self.panel.monitor.running() or self.panel.auto.state is not None:
            self.log("Robot đang chạy: chờ robot dừng hẳn rồi bấm lại nút 2")
            return
        if not self.panel.link.serial.isOpen():
            self.log("Chưa kết nối ESP32")
            return
        if not self.panel.monitor.frame_ok():
            return
        self.wait_until = time.monotonic() + MAP_REPLY_S
        self.panel.link.send("XYZ")

    def on_pose(self, x: float, y: float):
        self.wait_until = 0.0
        if self.cam_point is None or not all(np.isfinite((x, y))):
            return
        self.pairs.append((*self.cam_point, round(x, 2), round(y, 2)))
        self.cam_point = None
        self.file.save(self.calib, self.pairs)
        self.refresh()
        self.log(f"Đã lưu điểm khớp {len(self.pairs)}. {self.ui.lblMap.text()}")

    def on_delete(self):
        i = self.ui.listMap.currentRow()
        if 0 <= i < len(self.pairs):
            del self.pairs[i]
            self.file.save(self.calib, self.pairs)
            self.refresh()

    def on_clear(self):
        if self.pairs and self.confirm("Khớp tọa độ", "Xóa tất cả các điểm khớp tọa độ?"):
            self.pairs, self.cam_point = [], None
            self.file.save(self.calib, self.pairs)
            self.refresh()
