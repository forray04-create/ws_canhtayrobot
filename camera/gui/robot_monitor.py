"""Follows the robot from the firmware log lines and hands them to the other classes."""
import re
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from gui.controller import Controller

NUM = r"(-?\d+(?:\.\d+)?|nan|-?inf)"
RE_XYZ = re.compile(
    rf"\[XYZ\] X={NUM} Y={NUM} Z={NUM} mm BETA={NUM} deg \| cmd=\[{NUM} {NUM} {NUM} {NUM}\]")
RE_J5 = re.compile(rf"\[J5\] angle={NUM} target={NUM} busy=(\d) on=(\d) range=\[{NUM}, {NUM}\]")


class RobotMonitor(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.xyz_timer = QTimer()  # refresh pose shortly after a move finishes
        self.xyz_timer.setSingleShot(True)
        self.xyz_timer.setInterval(400)
        self.xyz_timer.timeout.connect(lambda: self.panel.link.send("XYZ", echo=False))
        self.current = None  # (x, y, z, beta) from the last [XYZ] line
        self.joint_labels = [self.ui.lblJ1, self.ui.lblJ2, self.ui.lblJ3, self.ui.lblJ4]
  # Robot state for the PLC (TT_RUN / CMD_FAULT), followed from the firmware log lines.
        self.axes_moving = set()  # joint ids with a GOTO / MOVE in progress
        self.homing = False
        self.path_running = False
        self.fault = None  # None = unknown until the ESP32 answers
        self.stop_latched = False  # an operator STOP also latches the firmware, but is not a fault
        self.j1_sign = None  # SIGN of ID1 reported by the firmware, None = not known yet
        self.ranges = {}  # joint id -> (min, max) deg reported by the firmware
        self.j5 = None  # joint 5: (angle, target, busy, pulses on, min, max), None = not known (old firmware?)
        self.last_rx = 0.0  # time of the last firmware line

    def running(self) -> bool:
        """Moving, or inside an automatic cycle (also while it waits for the valve)."""
        return bool(self.axes_moving or self.homing or self.path_running or self.panel.path.pending or self.panel.auto.state)

    def clear_motion(self):
        self.axes_moving.clear()
        self.homing = self.path_running = False

    def track(self, line: str):
        """Follows motion / fault from every firmware line."""
        m = re.match(r"\[POS ID(\d)\] homed=\d busy=(\d)", line)
        if m:
            (self.axes_moving.add if m.group(2) == "1" else self.axes_moving.discard)(int(m.group(1)))
            return
        m = re.match(r"\[(?:GOTO|MOVE) ID(\d)\] .* deg -> |\[RUN ID(\d)\] cmd=", line)
        if m:
            self.axes_moving.add(int(m.group(1) or m.group(2)))
            return
        m = re.match(r"\[DONE ID(\d)\]", line)
        if m:
            self.axes_moving.discard(int(m.group(1)))
        elif re.match(r"\[HOME ID\d\] (START|starts) |\[RUN\] ID\d phase=", line):
            self.homing = True
        elif line.startswith("[HOME COMPLETE]"):
            self.homing = False
            self.fault = False
        elif line.startswith("[PATH] RUN"):
            self.path_running = True
        elif line.startswith(("[PATH] DONE", "[PATH] ABORTED", "[WP1] X=", "[WP] empty")):
            self.clear_motion()  # the last two: PATH_PROBE answered, so no path is active
        elif line.startswith("[FAULT]"):
            self.clear_motion()
            self.fault = True
        elif line.startswith("[STOP]"):
            self.clear_motion()
            self.stop_latched = True
        elif line.startswith("[CLEAR FAULT] controller reset") or "=== FASTECH" in line:
            self.clear_motion()
            self.fault = self.stop_latched = False
        elif line.startswith("[SYSTEM] ") and " fault=" in line:  # reply to STATE
            self.fault = " fault=1" in line and (bool(self.fault) or not self.stop_latched)

    def j5_problem(self):
        """Why joint 5 cannot be used, or None (also when it is switched off)."""
        if not self.arm.use_j5:
            return None
        if self.j5 is None:
            self.panel.link.send("J5", echo=False)
            return "ESP32 chưa trả lời lệnh khớp 5. Chờ 2 giây rồi bấm lại; nếu vẫn báo thì nạp firmware mới."
        if self.j5[4:] != (self.arm.J5_MIN, self.arm.J5_MAX):
            return "Giới hạn khớp 5 trong ESP32 khác với giao diện: hãy nạp firmware mới."
        return None

    def frame_ok(self) -> bool:
        """Every move to X, Y, Z needs firmware with the same direction of joint 1 as the saved points."""
        problem = self.frame_problem()
        if problem:
            self.log(problem)
            QMessageBox.warning(self.ui, "Chiều khớp J1", problem)
        return problem is None

    def frame_problem(self):
        if self.j1_sign == self.arm.J1_SIGN:
            for j, (low, high) in sorted(self.ranges.items()):
                want = self.arm.MIN_DEG[j - 1], self.arm.MAX_DEG[j - 1]
                if max(abs(low - want[0]), abs(high - want[1])) > 0.01:  # a planned move could be refused half way
                    return (f"Giới hạn J{j} trong ESP32 là [{low:.0f}, {high:.0f}]°, giao diện dùng "
                            f"[{want[0]:.0f}, {want[1]:.0f}]°. Hãy nạp firmware mới rồi SET HOME.")
            return None
        if self.j1_sign is None:
            self.panel.link.send("CONFIG", echo=False)
            return "Chưa đọc được chiều khớp J1 từ ESP32. Chờ 2 giây rồi bấm lại."
        return ("ESP32 đang chạy firmware CŨ (J1 ngược chiều), nên robot sẽ đi sang phía đối diện. "
                "Hãy nạp firmware mới rồi SET HOME.")

    def handle_line(self, line: str):
        self.last_rx = time.monotonic()
        self.track(line)
        m = RE_J5.match(line)
        if m:       # not logged: polled during the automatic cycle
            v = [float(g) for g in m.groups()]
            self.j5 = v[0], v[1], v[2] == 1, v[3] == 1, v[4], v[5]
            self.ui.lblJ5.setText("KHÔNG DÙNG" if not self.arm.use_j5 and not self.j5[3] else
                                  f"{v[0]:8.1f} °" + ("" if self.j5[3] else " (tắt)"))
            if self.panel.auto.state == "turn":
                self.panel.auto.on_j5(*self.j5[1:4])
            return
        if self.panel.path.pending:
            m = re.match(r"\[POS ID(\d)\] homed=\d busy=(\d)", line)
            if m:  # silent polling while the robot returns HOME
                self.panel.path.pos_busy[int(m.group(1))] = m.group(2) == "1"
                if len(self.panel.path.pos_busy) == 4 and not any(self.panel.path.pos_busy.values()):
                    self.panel.path.pending = False
                    self.panel.path.home_wait_timer.stop()
                    self.log("Đã về HOME -> gửi quỹ đạo")
                    self.panel.path.send_path("PATH RUN")
                return
            if (line.startswith(("[ANGLE", "[GOTO ALL]", "[BUSY]", "[LOCK]", "[FAULT]", "[STOP]"))
                    and "already at target" not in line):
                self.panel.path.cancel(line)
        if self.panel.auto.state == "moving":
            m = re.match(r"\[POS ID(\d)\] homed=(\d) busy=(\d)", line)
            if m:  # silent polling during an automatic move
                self.panel.auto.on_pos(int(m.group(1)), m.group(2) == "1", m.group(3) == "1")
                return
        m = re.match(r"\[SPEED ID(\d)\] (\d+(?:\.\d+)?) deg/s", line)
        if m:
            self.panel.speeds.axis_speed[int(m.group(1))] = float(m.group(2))
            return
        self.log(line)
        m = re.match(rf"\[(?:(?:CFG|DEFAULT) ID(\d)\] .*\bRANGE=|RANGE ID(\d)\] )\[{NUM}, {NUM}\]", line)
        if m:
            self.ranges[int(m.group(1) or m.group(2))] = float(m.group(3)), float(m.group(4))
        m = re.match(r"\[(?:CFG|DEFAULT) ID1\] .*\bSIGN=([+-]1)\b|\[SIGN ID1\] ([+-]1)\.", line)
        if m:
            self.j1_sign = int(m.group(1) or m.group(2))
            if self.j1_sign != self.arm.J1_SIGN:
                self.panel.auto.disarm("firmware có J1 ngược chiều")
                self.set_status("FIRMWARE CŨ: J1 NGƯỢC CHIỀU, cần nạp lại ESP32", "#c62828")
        if "=== FASTECH" in line:  # restarted: back to the default speeds
            self.panel.link.send(self.panel.manual.J5_QUERY[self.arm.use_j5], echo=False)
            self.panel.speeds.axis_speed.clear()
            self.panel.manual.pending_home_speed = None
        if self.panel.manual.pending_home_speed is not None:
            self.panel.manual.on_home_speed_reply(line)
        if line.startswith(("[PATH] RUN", "[PATH] DONE", "[ANGLE", "[LOCK]", "[PATH] segment", "[BUSY]")):
            self.panel.manual.jog_until = 0.0  # started (path_running takes over), ended or refused
        if self.panel.auto.state == "path":
            self.panel.auto.on_path_line(line)
        if "FAULT" in line and "CLEAR FAULT]" not in line or line.startswith("[STOP]") or "=== FASTECH" in line:
            self.panel.auto.disarm(f"robot báo: {line}")
        m = RE_XYZ.search(line)
        if m:
            v = [float(g) for g in m.groups()]
            self.current = tuple(v[:4])
            self.ui.lblCurXYZ.setText(f"Hiện tại: X={v[0]:.2f}  Y={v[1]:.2f}  Z={v[2]:.2f}  BETA={v[3]:.2f}")
            for lbl, deg in zip(self.joint_labels, v[4:]):
                lbl.setText(f"{deg:8.2f} °")
            if self.panel.manual.jog_request:
                self.panel.manual.run_xyz_jog(self.current, v[4:])
            if time.monotonic() < self.panel.belt.wait_until:
                self.panel.belt.on_pose(v[0], v[1])
            if time.monotonic() < self.panel.box.centre_wait_until:
                self.panel.box.on_centre_pose(v[0], v[1])
            if self.panel.points.pending_save:
                self.panel.points.pending_save = False
                self.panel.points.add(*self.current)
            if self.panel.auto.state == "verify":
                self.panel.auto.on_pose(self.current)
            return
        if "[ARMED]" in line and self.panel.manual.pending_home:
            self.panel.manual.pending_home = False
            self.panel.link.send("HOME")
            self.set_status("ĐANG HOME...", "#6a1b9a")
        elif self.panel.manual.pending_home and ("[LOCK]" in line or "ARM first" in line or "[ARM] expired" in line):
            self.panel.manual.pending_home = False
            self.set_status("CHƯA HOME: driver đang SERVO OFF, bấm SERVO ALL ON trước" if "SERVO OFF" in line
                            else f"HOME BỊ CHẶN: {line}", "#bf5500")
        elif line.startswith("[ZERO LOST"):
            self.panel.auto.disarm("driver đã mất nguồn, vị trí HOME không còn đúng")
            self.set_status("MẤT VỊ TRÍ HOME (driver mất nguồn) – cần SERVO ON + SET HOME", "#c62828")
        elif "FAULT latched" in line:
            self.set_status("FAULT đang chốt – bấm Reset lỗi (CLEAR FAULT) trước", "#c62828")
        elif "[HOME COMPLETE]" in line or "all axes already homed" in line:
            self.set_status("ĐÃ HOME", "#2e7d32")
            if self.arm.use_j5:
                self.panel.link.send(f"J5 {self.arm.J5_HOME:.0f}")
            self.panel.link.send("XYZ", echo=False)
        elif "[FAULT]" in line:
            self.panel.manual.pending_home = False
            self.set_status("LỖI (FAULT) – xem log, rồi Reset lỗi", "#c62828")
        elif line.startswith("[PATH] RUN"):
            self.set_status("ĐANG CHẠY QUỸ ĐẠO", "#2e7d32")
        elif line.startswith("[PATH] DONE"):
            self.set_status("QUỸ ĐẠO XONG", "#2e7d32")
        elif line.startswith("[PATH] ABORTED"):
            self.set_status("QUỸ ĐẠO BỊ DỪNG", "#bf5500")
        elif line.startswith("[DONE ID"):
            self.xyz_timer.start()
        elif line.startswith("[STOP]"):
            self.set_status("ĐÃ DỪNG – bấm Reset lỗi để chạy tiếp", "#bf5500")
        elif line.startswith("[CLEAR FAULT] controller reset"):
            self.set_status("SẴN SÀNG", "#1565c0")
        elif "waiting for download" in line:
            self.log("ESP32 đang kẹt ở chế độ NẠP FIRMWARE (do DTR/RTS khi mở cổng) -> tự reset")
            self.panel.link.reset_esp32()
        elif "=== FASTECH" in line:
            self.set_status("ESP32 VỪA KHỞI ĐỘNG LẠI – cần SERVO ON + SET HOME", "#bf5500")
