"""Automatic cycle, started by a DATA_CB rising edge.

The steps come from RoutePlanner.auto_route(): suction at P2, release at P6, extra points above both. Every
step is verified before the next one."""
import re
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from common.records import CycleLog
from common.storage import LOG_DIR
from gui.controller import BOX_STEPS, Controller, HOME_POSE_CMD, PATH_PROBE
from robot.pack_planner import CarriedPart
from robot.planner import RoutePlanner

PATH_PROBE_S = 2.0                    # first question this long after the expected end, then repeated
AUTO_TOL_MM, AUTO_TOL_DEG = 2.0, 1.0  # measured pose must be this close before the next step
AUTO_VALVE_DWELL_S = 1.0              # time for the vacuum to build up / the part to let go
AUTO_VALVE_TIMEOUT_S = 4.0            # the PLC must confirm the valve step within this time
# False: confirm by reading Cmd_Van back from the PLC (the PLC program does not write TT_Van yet).
# True: also wait for TT_Van. Use it once the PLC sets TT_Van from the valve / a vacuum switch.
AUTO_REQUIRE_TT_VAN = False

# The box is checked twice per cycle. Every check needs pictures taken after the check started.
BOX_LOOK_S = 1.0                      # the tracker averages over about this time
TURN_TIMEOUT_S = 8.0                  # joint 5 must report its arrival within this time
CONFIRM_S = 3.0                       # the camera must see the part in its cell within this time after HOME
BOX_TIMEOUT_S = 5.0                   # no acceptable box within this time = automatic mode off


class AutoCycle(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.sensor = None  # last DATA_CB, None = unknown (no PLC)
        self.route = []  # steps calculated from the saved points, [] = impossible
        self.active = None  # route being executed; None = automatic mode off
        self.base = None  # route confirmed by the user ("follow": P6 differs in self.active)
  # None (idle) | "moving" (joint move, polling POS) | "path" (line, waiting for [PATH] DONE)
  # | "verify" (XYZ) | "valve" | "turn" (joint 5) | "box" (waiting for the camera) | "confirm" (is the part in its cell?)
        self.state = None
        self.step = 0  # index in self.active
        self.deadline = 0.0  # "path": give up after this time
        self.probe_at = 0.0  # "path": next PATH_PROBE
        self.valve_at = 0.0
        self.box_at = 0.0
        self.turn_until = 0.0
        self.next_waiting = False  # another part arrived during the cycle
        self.dry = False  # trial run into the next cell: no part, valve and counter stay untouched
        self.busy = {}
        self.cycles = CycleLog(LOG_DIR)
        self.timer = QTimer()
        self.timer.setInterval(500)
        self.timer.timeout.connect(self.poll)

    def wire(self):
        u = self.ui
        u.chkAuto.clicked.connect(self.on_clicked)  # clicked = user only, not setChecked()

    def on_clicked(self, checked: bool):
        if not checked:
            self.disarm("người dùng tắt")
            return
        self.ui.chkAuto.setChecked(False)  # stays off unless everything below passes
        problem = None
        if not self.panel.link.serial.isOpen():
            problem = "Chưa kết nối ESP32."
        elif not self.panel.plc.thread or self.panel.plc.status is None:
            problem = "Chưa kết nối PLC."
        elif self.panel.monitor.frame_problem():
            problem = self.panel.monitor.frame_problem()
        elif self.panel.monitor.j5_problem():
            problem = self.panel.monitor.j5_problem()
        elif not self.route:
            problem = self.ui.lblRoute.text()
        elif self.panel.box.ref.mode != "off":
            problem = self.panel.box.problem()
        if problem:
            QMessageBox.warning(self.ui, "Tự động", problem)
            return
        route = self.route
        if not self.confirm("Tự động", "Mỗi khi cảm biến phát hiện vật, robot sẽ TỰ CHẠY, không hỏi lại:\n"
                            + " → ".join(step.name for step in route)
                            + "\n\nRobot phải đang ở HOME khi bắt đầu.\n"
                              "Đảm bảo không có người trong vùng robot. Tiếp tục?"):
            return
        # The dialog runs an event loop: connections or points may have changed while it was open.
        if (not self.panel.link.serial.isOpen() or not self.panel.plc.thread or self.panel.plc.status is None
                or self.route_key(self.route) != self.route_key(route)):
            self.log("Tự động: kết nối hoặc điểm đã thay đổi -> không bật")
            return
        self.active = self.base = route
        self.next_waiting = False
        self.ui.chkAuto.setChecked(True)
        self.log("Tự động: BẬT" + (" (đang có vật: lấy vật ra rồi đặt lại để kích)" if self.sensor else ""))

    def on_dry_run(self):
        """One cycle into the next cell without a part, started by the button instead of the sensor."""
        if self.active is not None or self.panel.monitor.running() or not self.panel.monitor.frame_ok():
            return
        st = self.panel.plc.status
        problem = ("Hãy chọn 'Xếp lần lượt vào 4 ô' ở tab Tự động." if self.panel.box.ref.mode != "cells" else
                   "Chưa kết nối ESP32." if not self.panel.link.serial.isOpen() else
                   "Van đang HÚT: nhả vật trước khi chạy thử." if st is not None and st.cmd else
                   self.panel.monitor.j5_problem() or self.panel.box.problem() or (None if self.route else self.ui.lblRoute.text()))
        if problem:
            QMessageBox.warning(self.ui, "Chạy thử", problem)
            return
        route, cell = self.route, self.panel.box.cells.filled + 1
        if not self.confirm("Chạy thử", f"Robot sẽ chạy đủ 1 chu trình vào ô {cell} nhưng KHÔNG hút, không tính là đã xếp.\n"
                            "Băng tải phải TRỐNG tại P2, robot đang ở HOME.\nĐứng cạnh nút E-stop phần cứng. Tiếp tục?"):
            return
        # The dialog runs an event loop: something may have started or changed while it was open.
        if (not self.panel.link.serial.isOpen() or self.active is not None or self.panel.monitor.running()
                or self.route_key(self.route) != self.route_key(route)):
            self.log("Chạy thử: kết nối hoặc điểm đã thay đổi -> không chạy")
            return
        self.active = self.base = route
        self.next_waiting, self.dry = False, True
        self.log(f"Chạy thử vào ô {cell}: BẮT ĐẦU (không hút)")
        self.run_step(0)

    @staticmethod
    def route_key(route):
        """What the robot does, without the time estimates (they change with the speeds)."""
        return [(s.kind, s.name, s.pose, s.slow, s.open_, s.j5) for s in route]

    def plan_route(self, points):
        box = self.panel.box
        if box.ref.mode == "cells":     # P6 stands for the cell, which is calculated when the box is seen
            if len(points) < RoutePlanner.PLACE:
                raise ValueError(f"Cần đủ các điểm P1 đến P{RoutePlanner.PLACE} trong danh sách.")
            part = CarriedPart((*box.cells.PART_MM, box.cells.height), 0.0)
            return self.panel.speeds.planner().cell_route(points, points[RoutePlanner.PLACE - 1], self.ui.spinLift.value(),
                                                          part, [], box.cells.box_height, BOX_STEPS["cells"])[0]
        return self.panel.speeds.planner().auto_route(points, self.ui.spinLift.value(), BOX_STEPS[self.panel.box.ref.mode])

    def refresh_route(self):
        """Recalculates the extra points after a change of the saved points, speeds or approach height."""
        u = self.ui
        row = u.listRoute.currentRow()
        u.listRoute.clear()
        try:
            self.route = self.plan_route(self.panel.points.poses)
        except ValueError as exc:
            self.route = []
            u.lblRoute.setText(str(exc))
            u.lblRoute.setStyleSheet("font-weight: bold; color: #c62828;")
        else:
            how = {"check": "bắt đầu", "line": "thẳng", "joint": "vòng", "home": "vòng"}
            for i, s in enumerate(self.route):
                if s.kind in ("valve", "box", "turn"):
                    u.listRoute.addItem(f"{i + 1:2}. {s.name}")
                else:
                    u.listRoute.addItem(f"{i + 1:2}. {s.name:5} X={s.pose[0]:7.1f} Y={s.pose[1]:7.1f} Z={s.pose[2]:6.1f}"
                                        f"  {how[s.kind]}{' chậm' if s.slow else ''}")
            total = sum(s.seconds + (AUTO_VALVE_DWELL_S if s.kind == "valve" else 0) for s in self.route)
            text = f"Ước tính ít nhất {total:.0f} giây mỗi chu trình (chưa tính tăng/giảm tốc)."
            for n in (RoutePlanner.PICK,) if self.panel.box.ref.mode == "cells" else (RoutePlanner.PICK, RoutePlanner.PLACE):
                up = next(s.pose[2] for s in self.route if s.name == f"P{n}↑") - self.panel.points.poses[n - 1][2]
                if up < u.spinLift.value() - 0.01:
                    text += f"\nP{n}↑ chỉ cao được {up:.0f} mm vì giới hạn góc khớp / tầm với."
            u.lblRoute.setText(text)
            u.lblRoute.setStyleSheet("color: #37474f;")
            u.listRoute.setCurrentRow(self.step if self.state else row)
        if self.active is not None and self.route_key(self.route) != self.route_key(self.base):
            self.disarm("lộ trình đã thay đổi")
        try:
            pts = self.panel.speeds.planner().path_points(self.panel.points.poses) if self.panel.points.poses else []
            extra = [name for name, _ in pts if "~" in name]
            u.lblPathInfo.setText(f"START thêm {len(extra)} điểm vòng: {', '.join(extra)}" if extra
                                  else "START đi thẳng qua các điểm, không cần thêm điểm.")
            u.lblPathInfo.setStyleSheet("color: #37474f;")
        except ValueError as exc:
            u.lblPathInfo.setText(str(exc))
            u.lblPathInfo.setStyleSheet("font-weight: bold; color: #c62828;")
        self.panel.box.refresh_ref()

    def disarm(self, reason: str):
        """Stops the sequence. Never touches the valve, so a carried part is not dropped."""
        if self.active is None:
            return
        if self.state:
            self.cycles.end(CycleLog.STOPPED, reason)
        self.active = self.base = None
        self.dry = False
        self.state = None
        self.next_waiting = False
        self.timer.stop()
        self.ui.chkAuto.setChecked(False)
        self.log(f"Tự động: TẮT ({reason})")
        if self.panel.plc.status is not None and self.panel.plc.status.cmd:
            self.log("Van vẫn đang HÚT để không rơi vật. Đỡ vật rồi bấm NHẢ nếu cần.")

    def on_sensor(self, st):
        previous, self.sensor = self.sensor, st.sensor
        self.ui.lblSensor.setText("Cảm biến: CÓ VẬT" if st.sensor else "Cảm biến: trống")
        if self.active is None:
            return
        if st.fault and self.state:
            self.disarm("PLC báo lỗi giữa chu trình")
            return
        if self.dry:
            return
        # Rising edge only: an object already present at connect / switch-on never starts a move.
        if previous is not False or not st.sensor:
            return
        if self.state:
            self.next_waiting = True
            self.log("Tự động: có vật mới -> sẽ gắp sau khi xong chu trình")
        elif st.fault:
            self.log("Tự động: có vật nhưng PLC đang báo lỗi -> bỏ qua")
        elif self.panel.monitor.running() or self.panel.manual.pending_home or self.panel.manual.pending_home_speed:
            self.log("Tự động: có vật nhưng robot đang bận -> bỏ qua")
        else:
            self.run_step(0)

    def run_step(self, i: int):
        if i >= len(self.active):
            if self.panel.box.ref.mode == "cells" and not self.dry and self.state != "confirm":
                self.state = "confirm"
                self.box_at = time.monotonic()
                self.timer.start()
                return
            self.state = None
            self.timer.stop()
            if self.dry:
                self.disarm("chạy thử xong")
                return
            self.cycles.end(CycleLog.OK, place=RoutePlanner.release_pose(self.active))
            self.log("Tự động: XONG chu trình, chờ vật tiếp theo")
            if self.panel.box.ref.mode == "cells" and self.panel.box.cells.full:
                self.disarm("hộp đã đầy: thay hộp rồi bấm 'Hộp mới'")
                return
            again, self.next_waiting = self.next_waiting and self.sensor, False
            if again:  # arrived during the cycle and still there
                self.run_step(0)
            return
        if i == 0:
            self.active = self.base  # forget the box position of the previous cycle
            self.panel.box.forget_part()
        self.step = i
        step = self.active[i]
        if not self.dry:
            self.cycles.step(i, step.name)
        self.ui.listRoute.setCurrentRow(i)
        self.log(f"Tự động: bước {i + 1}/{len(self.active)} -> {step.name}")
        if step.kind == "check":  # the route is only valid from HOME
            self.state = "verify"
            self.panel.link.send("XYZ", echo=False)
        elif step.kind == "box":
            self.state = "box"  # the robot stands still
            self.box_at = time.monotonic()
        elif step.kind == "turn":
            self.state = "turn"
            self.turn_until = time.monotonic() + TURN_TIMEOUT_S
            self.send_turn()
        elif step.kind == "valve" and self.dry:
            self.run_step(i + 1)
            return
        elif step.kind == "valve":
            self.state = "valve"
            self.valve_at = time.monotonic()
            if self.panel.box.ref.mode == "cells" and not step.open_:
                self.panel.box.part_released()
            self.panel.plc.on_valve(step.open_)
        elif step.kind == "line":
            self.state = "path"
            self.deadline = time.monotonic() + 3 * step.seconds + 30
            self.probe_at = time.monotonic() + step.seconds + 2 * PATH_PROBE_S
            self.panel.speeds.send_joint_speed()
            speed = self.ui.spinSlowSpeed if step.slow else self.ui.spinPathSpeed
            self.panel.path.send_waypoints([step.pose], speed.value(), "PATH RUN")
        else:
            self.state = "moving"
            self.busy = {}
            self.panel.speeds.send_joint_speed()
            self.panel.link.send(HOME_POSE_CMD if step.kind == "home"
                      else "GOTOXYZ " + " ".join(f"{v:.2f}" for v in step.pose))
        self.timer.start()

    def send_turn(self):
        self.panel.link.send(f"J5 {self.active[self.step].j5:.1f}", echo=False)

    def on_j5(self, target: float, busy: bool, on: bool):
        """Status line of joint 5 while the cycle waits for it."""
        if on and not busy and abs(target - self.active[self.step].j5) < 0.06:
            self.run_step(self.step + 1)

    def poll(self):
        if self.state == "turn":
            if time.monotonic() > self.turn_until:
                self.disarm("khớp 5 không báo đã xoay xong")
            else:
                self.send_turn()    # absolute angle: sending it again is harmless, and it is answered with the status
            return
        if self.state == "path":
            if time.monotonic() > self.deadline:
                self.panel.link.send_now("STOP")  # also ends the cycle
                self.log("Tự động: đoạn thẳng không xong đúng hạn -> đã gửi STOP")
            elif time.monotonic() > self.probe_at:
                self.probe_at = time.monotonic() + PATH_PROBE_S
                self.panel.link.send(PATH_PROBE, echo=False)
            return
        if self.state == "box":
            self.on_box()
            return
        if self.state == "confirm":
            self.on_confirm()
            return
        if self.state != "valve":
            self.panel.link.send("POS" if self.state == "moving" else "XYZ", echo=False)
            return
        elapsed = time.monotonic() - self.valve_at
        want = self.active[self.step].open_
        st = self.panel.plc.status
        confirmed = st is not None and st.cmd == want and (st.is_open == want or not AUTO_REQUIRE_TT_VAN)
        if elapsed >= AUTO_VALVE_DWELL_S and confirmed:
            self.run_step(self.step + 1)
        elif elapsed >= AUTO_VALVE_TIMEOUT_S:
            signal = "TT_Van" if st is not None and st.cmd == want else "Cmd_Van"
            self.disarm(f"{signal} không báo {'mở' if want else 'đóng'} sau {AUTO_VALVE_TIMEOUT_S:.0f} s")

    def on_box(self):
        """Continues only with a box that was seen after this step started."""
        problem = self.panel.box.problem(self.box_at + BOX_LOOK_S)
        if not problem and self.panel.box.ref.mode == "cells" and self.panel.box.carry is None and not self.dry:  # at HOME, part still on the belt
            problem = self.panel.box.look_at_part()
        if problem:
            if time.monotonic() - self.box_at > BOX_TIMEOUT_S:
                self.disarm(problem)
            return
        if self.panel.box.ref.mode in ("follow", "cells"):
            try:
                if self.panel.box.ref.mode == "cells":
                    place, self.active = self.panel.box.next_route()
                else:
                    place = self.panel.box.target()
                    self.active = self.plan_route(self.place_at(place))  # same steps up to here, only P6 differs
            except ValueError as exc:   # possible for the free cell, but not with this part
                self.disarm(str(exc))
                return
            self.log(("Tự động: thả theo hộp tại" if self.panel.box.ref.mode == "follow" else f"Tự động: thả vào ô {self.panel.box.cells.filled + 1} tại")
                     + " X={:.1f} Y={:.1f}".format(*place))
        self.run_step(self.step + 1)

    def on_confirm(self):
        """The PLC does not report whether the suction holds a part, so the camera looks into the cell."""
        box = self.panel.box
        cell = box.cells.filled     # just filled: number of the cell, counted from 1
        used = box.occupied(box.place_corners, self.box_at)
        good, text = box.placed_check(cell - 1) if used and used[cell - 1] else (False, "")
        if good or text and time.monotonic() - self.box_at > CONFIRM_S:
            self.log(f"Tự động: camera xác nhận có vật trong ô {cell}: {text}")
            self.run_step(self.step + 1)
            if not good:    # the next part could hit it
                self.disarm(f"vật trong ô {cell} {text}. Chỉnh lại vật rồi bật lại tự động")
        elif text:
            return      # one bad picture is not enough
        elif time.monotonic() - self.box_at > CONFIRM_S:
            if used:
                box.set_filled(cell - 1)
                self.disarm(f"KHÔNG thấy vật trong ô {cell}: P2 chưa hút được hoặc vật rơi dọc đường, ô này được tính lại là trống")
            else:
                self.disarm(f"camera không kiểm tra được ô {cell}")

    def place_at(self, place):
        points = list(self.panel.points.poses)
        points[RoutePlanner.PLACE - 1] = place
        return points

    def on_path_line(self, line: str):
        """Replies while a straight line is planned / running. POS cannot be used: busy=0 during a path."""
        m = re.match(r"\[PATH\] RUN .*~(\d+(?:\.\d+)?) s", line)
        if m:
            self.deadline = time.monotonic() + 3 * float(m.group(1)) + 30
            self.probe_at = time.monotonic() + float(m.group(1)) + PATH_PROBE_S
        elif line.startswith(("[PATH] DONE", "[WP1] X=")):
            self.state = "verify"  # XYZ then shows whether the robot really is at the target
        elif (line.startswith(("[PATH] segment", "[PATH] no ", "[PATH] cannot", "[PATH] more", "[PATH] ABORTED",
                               "[LOCK]", "[ANGLE"))
              or line.startswith("[WP]") and "not added" in line or "param read fail" in line):
            self.disarm(f"robot từ chối đoạn thẳng: {line}")

    def on_pos(self, joint: int, homed: bool, busy: bool):
        if not homed:
            self.disarm(f"ID{joint} chưa home")
            return
        self.busy[joint] = busy
        if len(self.busy) == 4 and not any(self.busy.values()):
            self.state = "verify"  # idle is not enough: the move may have been refused

    def on_pose(self, pose):
        step = self.active[self.step]
        *xyz, beta = pose
        *txyz, tbeta = step.pose
        dist = sum((a - b) ** 2 for a, b in zip(xyz, txyz)) ** 0.5
        dbeta = abs((beta - tbeta + 180) % 360 - 180)
        if dist <= AUTO_TOL_MM and dbeta <= AUTO_TOL_DEG:  # NaN also fails this test
            self.run_step(self.step + 1)
        else:
            self.disarm(("robot không ở HOME, bấm 'Về tư thế HOME' trước" if step.kind == "check"
                              else f"robot dừng nhưng không ở {step.name}") + ", "
                             f"lệch {dist:.1f} mm / {dbeta:.1f}°")
