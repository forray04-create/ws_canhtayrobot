"""The saved points P1, P2, ..."""
import shutil

from PySide6.QtWidgets import QMessageBox

from common.storage import JsonFile
from gui.controller import Controller


class PointList(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.pending_save = False  # XYZ sent by "save point", next [XYZ] line becomes a point
        self.file = JsonFile("robot_points.json")  # saved points survive a restart
        self.poses = []

    def wire(self):
        u = self.ui
        u.btnSavePoint.clicked.connect(self.on_save)
        u.btnAddPoint.clicked.connect(self.on_add)
        u.btnGotoPoint.clicked.connect(self.on_goto)
        u.btnUpPoint.clicked.connect(lambda: self.move(-1))
        u.btnDownPoint.clicked.connect(lambda: self.move(+1))
        u.btnDelPoint.clicked.connect(self.on_delete)
        u.btnClearPoints.clicked.connect(self.on_clear)
        u.listPoints.itemDoubleClicked.connect(self.on_point_to_spins)

    def load(self):
        try:
            saved = self.file.read()
            if isinstance(saved, dict):
                self.poses = [tuple(p) for p in saved["points"]]
            else:  # plain list: saved while joint 1 had the wrong sign -> same places, Y mirrored
                old = self.file.path.with_name("robot_points_truoc_khi_doi_Y.json")
                if not old.exists():
                    shutil.copy2(self.file.path, old)
                self.poses = [tuple(round(v, 2) for v in (*self.arm.mirror_y(x, y), z, b)) for x, y, z, b in saved]
                self.save()
                self.log(f"Đã đổi Y của {len(self.poses)} điểm P theo chiều J1 mới. File cũ: {old.name}")
        except (OSError, ValueError, TypeError, KeyError):
            self.poses = []
        self.refresh()

    def save(self):
        self.file.write({"j1_sign": self.arm.J1_SIGN, "points": self.poses})

    def refresh(self, select: int = -1):
        lst = self.ui.listPoints
        lst.clear()
        for i, (x, y, z, b) in enumerate(self.poses, 1):
            lst.addItem(f"P{i}:  X={x:8.2f}  Y={y:8.2f}  Z={z:8.2f}  BETA={b:6.2f}")
        if 0 <= select < lst.count():
            lst.setCurrentRow(select)
        self.panel.auto.refresh_route()

    def add(self, x, y, z, b):
        if len(self.poses) >= 10:
            QMessageBox.warning(self.ui, "Lưu điểm", "Tối đa 10 điểm (giới hạn của firmware).")
            return
        self.poses.append((round(x, 2), round(y, 2), round(z, 2), round(b, 2)))
        self.save()
        self.refresh(len(self.poses) - 1)
        self.log(f"Đã lưu P{len(self.poses)}: X={x:.2f} Y={y:.2f} Z={z:.2f} BETA={b:.2f}")

    def on_save(self):
        if not self.panel.monitor.frame_ok():
            return
        self.pending_save = True
        self.panel.link.send("XYZ")

    def on_add(self):
        self.add(*self.panel.manual.spin_pose())

    def selected_index(self):
        i = self.ui.listPoints.currentRow()
        return i if 0 <= i < len(self.poses) else None

    def on_point_to_spins(self, *_):
        i = self.selected_index()
        if i is None:
            return
        u = self.ui
        for spin, v in zip((u.spinX, u.spinY, u.spinZ, u.spinBeta), self.poses[i]):
            spin.setValue(v)

    def on_goto(self):
        i = self.selected_index()
        if i is None:
            QMessageBox.information(self.ui, "Đi tới điểm", "Chọn một điểm trong danh sách trước.")
            return
        if not self.panel.monitor.frame_ok():
            return
        x, y, z, b = self.poses[i]
        if self.confirm("Đi tới điểm", f"Đi tới P{i + 1}: X={x} Y={y} Z={z} BETA={b}?"):
            self.panel.speeds.send_joint_speed()
            self.panel.link.send(f"GOTOXYZ {x:.2f} {y:.2f} {z:.2f} {b:.2f}")

    def move(self, d: int):
        i = self.selected_index()
        if i is None or not 0 <= i + d < len(self.poses):
            return
        self.poses[i], self.poses[i + d] = self.poses[i + d], self.poses[i]
        self.save()
        self.refresh(i + d)

    def on_delete(self):
        i = self.selected_index()
        if i is not None:
            del self.poses[i]
            self.save()
            self.refresh(min(i, len(self.poses) - 1))

    def on_clear(self):
        if self.poses and self.confirm("Xóa điểm", "Xóa tất cả các điểm đã lưu?"):
            self.poses = []
            self.save()
            self.refresh()
