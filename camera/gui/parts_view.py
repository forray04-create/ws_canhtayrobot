"""Recognised parts on the belt (display only)."""
import numpy as np
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QMessageBox, QTableWidgetItem

from gui.controller import Controller, MAP_SAMPLES
from robot.planner import RoutePlanner
from vision.vision_thread import VisionThread

PART_CLEAR_MM = 15.0                  # "Đưa tọa độ vào ô": stay at least this far above P2


class PartsView(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.thread = None  # VisionThread, started on first use and then kept
        self.ready = False
        self.parts = []  # last detection
        self.camera_problem = ""  # why the position of the camera is not known at the moment
        self.still_samples = []  # (part id, x, y) while exactly one part stands still

    def wire(self):
        u = self.ui
        u.chkDetect.toggled.connect(lambda _: self.update())
        u.btnPartToSpins.clicked.connect(self.on_part_to_spins)

    def setup_table(self):
        t = self.ui.tblParts
        heads = ["Vật", "Loại", "Robot X, Y", "Băng X, Y", "Góc °", "Dài×Rộng", "Tin cậy", "Trạng thái"]
        t.setColumnCount(len(heads))
        t.setHorizontalHeaderLabels(heads)
        t.verticalHeader().hide()
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.NoSelection)

    def update(self):
        """Connects the detector to the camera, or disconnects it, after either was switched."""
        wanted = self.panel.camera.thread is not None and self.ui.chkDetect.isChecked()
        if wanted and self.thread is None:
            if self.panel.auto.state is not None:  # loading torch can delay the GUI, not during a robot cycle
                self.log("Robot đang chạy chu trình: hãy bật nhận diện sau khi chu trình xong")
                self.ui.chkDetect.setChecked(False)
                return
            self.ready = False
            self.thread = VisionThread()
            self.thread.loaded.connect(self.on_loaded)
            self.thread.box_ready.connect(self.panel.box.on_found)
            self.thread.parts_ready.connect(self.on_parts)
            self.thread.camera_checked.connect(self.on_camera_checked)
            self.thread.skipped.connect(lambda msg: self.log(f"Nhận diện: bỏ qua 1 ảnh lỗi ({msg})"))
            self.thread.failed.connect(self.on_failed)
            self.thread.start()
        if self.thread:
            self.thread.source = self.panel.camera.thread if wanted else None
        if self.panel.camera.thread:
            self.panel.camera.thread.belt_map = self.panel.belt.map
            if not wanted:
                self.panel.camera.thread.overlay = (0.0, [], None)
        self.parts, self.still_samples = [], []
        self.camera_problem = "Đang kiểm tra vị trí camera." if wanted else ""
        self.panel.box.found, self.panel.box.found_at = None, 0.0
        self.panel.box.clear = None
        self.ui.lblBox.setText("Hộp trắng: ---")
        self.panel.box.refresh_cells()
        self.panel.box.refresh_ref()
        self.ui.tblParts.setRowCount(0)
        self.panel.belt.update_buttons()
        self.ui.lblDetect.setText(
            "Nhận diện: tắt" if not self.ui.chkDetect.isChecked() else "Nhận diện: chờ bật camera" if not wanted
            else "Nhận diện: đang chờ ảnh..." if self.ready else "Nhận diện: đang nạp mô hình (vài giây)...")

    def on_loaded(self):
        self.ready = True
        self.log("Đã nạp mô hình nhận diện vật")
        self.panel.belt.refresh()

    def on_camera_checked(self, problem: str, shift: float, new: bool):
        if problem and problem != self.camera_problem:
            self.log(problem)
        self.camera_problem = problem
        if new:
            self.still_samples = []
            self.log(f"Camera lệch {shift:.1f} px so với lúc khớp tọa độ: đã tự bù"
                     + (". Hãy siết chặt giá camera." if shift > 3 else ""))

    def on_failed(self, msg: str):
        self.thread.wait()  # run() is returning
        self.thread, self.ready = None, False
        self.ui.chkDetect.setChecked(False)
        self.ui.lblDetect.setText(f"Nhận diện LỖI: {msg}")
        self.log(f"Lỗi nhận diện vật: {msg}")

    def on_parts(self, parts, seconds: float):
        if self.thread is None or self.thread.source is None:  # late result after switching off
            return
        self.ui.lblDetect.setText(f"Nhận diện: {len(parts)} vật, {'có' if self.panel.box.found else 'không thấy'} hộp trắng "
                                 f"({seconds * 1000:.0f} ms)")
        self.parts = parts
        still = [p for p in parts if p.still and p.dot]
        if len(parts) != 1 or not still or self.still_samples and self.still_samples[0][0] != still[0].id:
            self.still_samples = []
        else:
            self.still_samples = (self.still_samples + [(still[0].id, still[0].x, still[0].y)])[-MAP_SAMPLES:]
        self.panel.belt.update_buttons()
        t = self.ui.tblParts
        t.setRowCount(len(parts))
        for row, p in enumerate(parts):
            state = "đứng yên" if p.still else "đang đo" if p.speed != p.speed else f"chạy {p.speed:.0f} mm/s"
            for col, text in enumerate((f"#{p.id}", p.kind or "?", 
                                        "{:.1f}, {:.1f}".format(*self.panel.belt.map.to_robot(p.x, p.y))
                                        if self.panel.belt.map and p.dot else "chưa khớp" if p.dot else "---",
                                        p.text, f"{p.angle:.0f}",
                                        f"{p.length:.0f}×{p.width:.0f}", f"{p.confidence:.0%}", state)):
                t.setItem(row, col, QTableWidgetItem(text))

    def on_part_to_spins(self):
        """Fills the manual boxes with a pose above the part. Does not move the robot."""
        if self.panel.belt.map is None or len(self.still_samples) < MAP_SAMPLES:
            return
        if len(self.panel.points.poses) < RoutePlanner.PICK:
            QMessageBox.warning(self.ui, "Tọa độ vật", "Cần có điểm P2 để biết độ cao an toàn trên băng.")
            return
        x, y = self.panel.belt.map.to_robot(*np.mean([s[1:] for s in self.still_samples], axis=0))
        low = self.panel.points.poses[RoutePlanner.PICK - 1][2] + PART_CLEAR_MM
        for z in np.arange(self.arm.home_pose[2], low, -5.0):  # as high as possible
            move = self.panel.speeds.planner().joint_move(self.arm.HOME_JOINTS, (x, y, z, 0.0))
            if move and move[2] >= low:
                break
        else:
            QMessageBox.warning(self.ui, "Tọa độ vật", f"Robot không tới được phía trên vật: X={x:.1f} Y={y:.1f}.")
            return
        u = self.ui
        for spin, v in zip((u.spinX, u.spinY, u.spinZ, u.spinBeta), (x, y, z, 0.0)):
            spin.setValue(v)
        u.tabs.setCurrentWidget(u.tabManual)
        self.log(f"Đã điền tọa độ phía trên vật: X={x:.1f} Y={y:.1f} Z={z:.1f}. Đưa robot về HOME trước, "
                 "rồi bấm Đi tới tọa độ")
