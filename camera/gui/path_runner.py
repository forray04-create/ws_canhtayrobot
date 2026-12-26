"""START / check of the path through all saved points."""
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from gui.controller import Controller, HOME_POSE_CMD


class PathRunner(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.home_wait_timer = QTimer()  # START: poll POS until the move to HOME has finished
        self.home_wait_timer.setInterval(500)
        self.home_wait_timer.timeout.connect(lambda: self.panel.link.send("POS", echo=False))
        self.pending = False  # START: going to HOME first, path is sent when all axes idle
        self.pos_busy = {}  # joint id -> busy flag from the last POS reply
        self.poses = []  # points of the last START / PATH CHECK, arc points included

    def wire(self):
        u = self.ui
        u.btnStart.clicked.connect(self.on_start)
        u.btnPathCheck.clicked.connect(lambda: self.run(check_only=True))

    def cancel(self, reason: str):
        if self.pending:
            self.pending = False
            self.home_wait_timer.stop()
            self.log(f"Hủy chạy quỹ đạo: {reason}")

    def run(self, check_only: bool):
        if not self.panel.points.poses:
            QMessageBox.information(self.ui, "Quỹ đạo", "Chưa có điểm nào. Bấm 'Lưu vị trí hiện tại'.")
            return
        if not self.panel.monitor.frame_ok():
            return
        u = self.ui
        try:
            pts = self.panel.speeds.planner().path_points(self.panel.points.poses)
        except ValueError as exc:
            QMessageBox.warning(self.ui, "Quỹ đạo", str(exc))
            return
        self.poses = [pose for _, pose in pts]  # saved points + arc points
        if check_only:
            self.send_path("PATH CHECK")
            return
        if not self.confirm(
                "START", f"Robot sẽ VỀ HOME trước, rồi chạy quỹ đạo {u.spinPathSpeed.value():.0f} mm/s qua:\n"
                         + " → ".join(name for name, _ in pts)
                         + "\n\nĐứng cạnh nút E-stop phần cứng. Tiếp tục?"):
            return
        # Path always starts from HOME: GOTO HOME, wait until every axis is idle (POS), then PATH RUN.
        self.pending = True
        self.pos_busy = {}
        self.panel.speeds.send_joint_speed()
        self.panel.link.send(HOME_POSE_CMD)
        self.home_wait_timer.start()
        self.set_status("ĐANG VỀ HOME TRƯỚC KHI CHẠY QUỸ ĐẠO", "#2e7d32")

    def send_path(self, final_cmd: str):
        self.panel.speeds.send_joint_speed()
        self.send_waypoints(self.poses, self.ui.spinPathSpeed.value(), final_cmd)

    def send_waypoints(self, poses, speed: float, final_cmd: str):
        self.panel.link.send("WP CLEAR", echo=False)
        for pose in poses:
            self.panel.link.send("WP ADD " + " ".join(f"{v:.2f}" for v in pose), echo=False)
        self.panel.link.send(f"PATH STEP {self.ui.spinPathStep.value():.1f}", echo=False)
        self.panel.link.send(f"PATH SPEED {speed:.1f}", echo=False)
        self.panel.link.send(final_cmd)

    def on_start(self):
        self.run(check_only=False)
