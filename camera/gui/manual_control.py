"""HOME, servo, stop, joint jog, XYZ jog and moves to a typed position."""
import time

import numpy as np

from common.storage import JsonFile
from gui.controller import Controller, HOME_POSE_CMD

JOG_REPLY_S = 2.0                     # XYZ jog: longest wait for the pose, and then for the start of the move
JOG_SAME_MM, JOG_SAME_DEG = 0.6, 0.5  # measured this close to the last jog target = continue from that target


class ManualControl(Controller):
    J5_QUERY = {True: "J5", False: "J5 OFF"}     # both are answered with the status line

    def __init__(self, panel):
        super().__init__(panel)
        self.j5_file = JsonFile("joint5.json")
        try:
            self.arm.use_j5 = self.j5_file.read()["use"] is True
        except (OSError, ValueError, KeyError, TypeError):
            self.arm.use_j5 = False     # the servo can wind up its hose: only used when it was switched on
        self.pending_home = False  # ARM sent, waiting for [ARMED] to send HOME
        self.jog_request = None  # (axis 0..2, mm): XYZ jog waiting for the pose
        self.jog_target = None  # where the last XYZ jog went
        self.jog_until = 0.0  # no new XYZ jog before this time, unless the move has started / ended
        self.pending_home_speed = None  # HOMESPEED sent, ARM follows after the reply

    def wire(self):
        u = self.ui
        u.btnServoOn.clicked.connect(lambda: self.panel.link.send("SERVO ALL ON"))
        u.btnServoOff.clicked.connect(self.on_servo_off)
        u.btnReset.clicked.connect(lambda: self.panel.link.send("CLEAR FAULT"))
        u.btnHome.clicked.connect(self.on_home)
        u.btnGoHome.clicked.connect(self.on_go_home)
        u.btnStop.clicked.connect(lambda: self.panel.link.send_now("STOP"))
        u.btnEStop.clicked.connect(self.on_estop)
        for j in range(1, 5):
            getattr(u, f"btnJ{j}Minus").clicked.connect(lambda _=False, j=j: self.jog(j, -1))
            getattr(u, f"btnJ{j}Plus").clicked.connect(lambda _=False, j=j: self.jog(j, +1))
        u.chkJ5.clicked.connect(self.on_use_j5)  # clicked = user only
        self.show_j5()
        u.btnJ5Minus.clicked.connect(lambda: self.jog_j5(-1))
        u.btnJ5Plus.clicked.connect(lambda: self.jog_j5(+1))
        for i, axis in enumerate("XYZ"):
            getattr(u, f"btn{axis}Minus").clicked.connect(lambda _=False, i=i: self.jog_xyz(i, -1))
            getattr(u, f"btn{axis}Plus").clicked.connect(lambda _=False, i=i: self.jog_xyz(i, +1))
        u.btnReadXYZ.clicked.connect(lambda: self.panel.link.send("XYZ"))
        u.btnIK.clicked.connect(lambda: self.panel.link.send("IK " + self.spin_pose_text()))
        u.btnSend.clicked.connect(self.on_send)
        u.btnCmdSend.clicked.connect(self.on_raw_cmd)
        u.txtCmd.returnPressed.connect(self.on_raw_cmd)

    def spin_pose(self):
        u = self.ui
        return u.spinX.value(), u.spinY.value(), u.spinZ.value(), u.spinBeta.value()

    def spin_pose_text(self):
        return " ".join(f"{v:.2f}" for v in self.spin_pose())

    def on_home(self):
        all_axes = self.ui.chkRehomeAll.isChecked()
        if not self.confirm("SET HOME", "Robot sẽ chuyển động để tìm cảm biến ORG"
                            + (" (cả 4 trục)" if all_axes else " (các trục chưa home)")
                            + "." + self.j5_warning() + "\nĐứng cạnh nút E-stop phần cứng. Tiếp tục?"):
            return
        self.pending_home_speed = (round(self.ui.spinHomeSpeed.value()), all_axes)
        self.panel.link.send(f"HOMESPEED {self.pending_home_speed[0]}")  # ARM + HOME follow after the reply

    def j5_warning(self) -> str:
        """The servo of joint 5 has no stop and jumps to its angle when its pulses start (after HOME)."""
        j5 = self.panel.monitor.j5
        return "" if not self.arm.use_j5 or j5 and j5[3] else (f"\n\nKHỚP 5 đang không có xung: sau khi HOME nó sẽ QUAY NHANH về {self.arm.J5_HOME:.0f}°. "
                                        "Hãy xoay đầu hút bằng tay về gần tư thế đó trước, để không giật đứt dây và ống hơi.\n")

    def on_home_speed_reply(self, line: str):
        percent, all_axes = self.pending_home_speed
        old_firmware = line.startswith("[INPUT] unknown command")
        if line.startswith("[BUSY]") or old_firmware and percent != 100:
            self.pending_home_speed = None
            self.set_status("CHƯA HOME: robot đang bận" if not old_firmware else
                            "CHƯA HOME: nạp firmware mới để đổi tốc độ, hoặc đặt 100%", "#bf5500")
            return
        if not old_firmware and not line.startswith(f"[HOMESPEED] {percent} %"):
            return
        self.pending_home_speed = None
        if all_axes:
            self.panel.link.send("UNHOME ALL")
        self.panel.link.send("ARM")
        self.pending_home = True

    def on_go_home(self):
        if self.confirm("Về HOME", "Đưa robot về tư thế HOME (GOTO ALL 0 0 -90 0)?"):
            self.panel.speeds.send_joint_speed()
            self.panel.link.send(HOME_POSE_CMD)
            if self.arm.use_j5:
                self.panel.link.send(f"J5 {self.arm.J5_HOME:.0f}")

    def on_servo_off(self):
        if not self.confirm("SERVO ALL OFF", "Cả 4 động cơ sẽ MẤT LỰC GIỮ, tay robot có thể RƠI XUỐNG.\n"
                            "Đã đỡ chắc tay robot và không có người bên dưới?"):
            return
        self.panel.auto.disarm("SERVO ALL OFF")
        self.panel.path.cancel("SERVO ALL OFF")
        self.pending_home = False
        self.pending_home_speed = None
        self.panel.link.send("SERVO ALL OFF")  # the firmware refuses it while an axis is moving

    def on_estop(self):
        if self.panel.link.serial.isOpen():
            self.panel.monitor.fault = True
        self.panel.link.send_now("ESTOP")
        self.set_status("DỪNG KHẨN CẤP – bấm Reset lỗi", "#c62828")

    def jog(self, joint: int, sign: int):
        step = self.ui.spinJogStep.value() * sign
        self.panel.speeds.send_joint_speed()
        self.panel.link.send(f"MOVE {joint} {step:.2f}")

    def show_j5(self):
        u, on = self.ui, self.arm.use_j5
        u.chkJ5.setChecked(on)
        u.btnJ5Minus.setEnabled(on)
        u.btnJ5Plus.setEnabled(on)
        u.lblJ5.setText("---" if on else "KHÔNG DÙNG")

    def on_use_j5(self, on: bool):
        """Switched off: no command ever goes to the servo and parts are not turned before they are released."""
        if self.panel.auto.state or self.panel.monitor.running():
            self.log("Robot đang chạy: chưa đổi được 'Dùng khớp 5'")
        elif not on or self.confirm("Dùng khớp 5", "Chỉ bật khi servo giữ góc đứng yên, không tự xoay.\n"
                                    f"Sau SET HOME nó sẽ QUAY NHANH về {self.arm.J5_HOME:.0f}°: đầu hút phải ở gần tư thế đó, "
                                    "dây và ống hơi đủ chùng. Bật?"):
            self.arm.use_j5 = on
            self.j5_file.write({"use": on})
            self.log("Khớp 5: " + ("DÙNG" if on else "KHÔNG DÙNG, đầu hút phải được khóa cứng ở tư thế giữa"))
            if self.panel.link.serial.isOpen():
                self.panel.link.send(self.J5_QUERY[on], echo=False)
            self.panel.auto.refresh_route()     # other steps -> also switches a running automatic mode off
        self.show_j5()

    def jog_j5(self, sign: int):
        """Joint 5 is a servo beside the four drivers: it has its own commands."""
        if not self.arm.use_j5:
            return
        if self.panel.auto.state:
            self.log("Robot đang chạy chu trình: chưa xoay khớp 5")
            return
        self.panel.link.send(f"J5 MOVE {self.ui.spinJogStep.value() * sign:.1f}")

    def jog_xyz(self, axis: int, sign: int):
        """One step along X, Y or Z in a straight line. The move starts when the pose has been read."""
        if self.panel.monitor.running() or self.pending_home or self.pending_home_speed or time.monotonic() < self.jog_until:
            self.log("Robot đang chạy: chờ dừng rồi bấm lại")
            return
        if not self.panel.monitor.frame_ok():
            return
        self.jog_request = (axis, sign * self.ui.spinXyzStep.value())
        self.jog_until = time.monotonic() + JOG_REPLY_S
        self.panel.link.send("XYZ", echo=False)

    def run_xyz_jog(self, pose, joints):
        (axis, delta), self.jog_request = self.jog_request, None
        if time.monotonic() > self.jog_until or self.panel.monitor.running():
            return  # late reply: the operator no longer expects a move
        if not all(np.isfinite((*pose, *joints))):
            self.jog_until = 0.0
            return
        base, last = pose, self.jog_target
        if last and np.linalg.norm(np.subtract(pose[:3], last[:3])) < JOG_SAME_MM and abs(pose[3] - last[3]) < JOG_SAME_DEG:
            base = last  # steps add up exactly, without the small servo error of every stop
        target = tuple(round(v + (delta if i == axis else 0.0), 2) for i, v in enumerate(base))
        u = self.ui
        speed = u.spinXyzSpeed.value()
        if self.panel.speeds.planner().line_move(tuple(joints), target, speed) is None:
            self.jog_until = 0.0
            self.set_status(f"KHÔNG ĐI ĐƯỢC {'XYZ'[axis]} {delta:+.1f} mm: ngoài tầm với hoặc giới hạn góc khớp", "#bf5500")
            self.log("Robot không chạy: điểm X={:.1f} Y={:.1f} Z={:.1f} ngoài tầm với hoặc giới hạn góc khớp".format(*target))
            return
        self.jog_target = target
        self.jog_until = time.monotonic() + JOG_REPLY_S
        self.log(f"{'XYZ'[axis]} {delta:+.1f} mm, {speed:.0f} mm/s")
        self.panel.speeds.send_joint_speed()
        self.panel.path.send_waypoints([target], speed, "PATH RUN")

    def on_send(self):
        if not self.panel.monitor.frame_ok():
            return
        x, y, z, b = self.spin_pose()
        if self.confirm("GOTOXYZ", f"Đi tới X={x:.2f} Y={y:.2f} Z={z:.2f} BETA={b:.2f}?"):
            self.panel.speeds.send_joint_speed()
            self.panel.link.send("GOTOXYZ " + self.spin_pose_text())

    def on_raw_cmd(self):
        text = self.ui.txtCmd.text().strip()
        if text.upper() == "ESTOP":
            self.on_estop()
        elif text:
            self.panel.link.send(text.upper())
        if text:
            self.ui.txtCmd.clear()
