"""White box: reference position, centre, cells and the place for the next part."""
import json
import time

import numpy as np
from PySide6.QtWidgets import QMessageBox

from common.storage import JsonFile
from gui.controller import BOX_STEPS, Controller, MAP_REPLY_S
from gui.plan_view import PlanView
from placing.box_cells import BoxCells
from placing.box_reference import BoxReference
from placing.box_shape import BoxShape
from placing.table_view import TableView
from robot.planner import RoutePlanner
from vision.top_face import TopFace

BOX_AGE_S = 1.5                       # older results do not count
COUNT_LOOKS = 10                      # the camera must see the same cells occupied this often (about 2 s) to count again
PART_LOOKS, PART_SPREAD_DEG = 4, 4.0  # position and angle of the part are averaged over this many pictures
TOOL_MAX_MM = 25.0                    # a larger offset of the suction cup is not plausible
PLAN_PX = 0.5                         # the cells are planned again when the outline moved more than this


class BoxControl(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.found = None  # white box on the table (vision.box_vision.Box)
        self.found_at = 0.0  # capture time of self.found
        self.load_tool()
        self.ref = BoxReference(self.arm)  # mode, saved outline and its P6
        self.cells = BoxCells(self.arm)  # touched box centre, used cells, part height
        self.clear = None  # outline when the whole box was visible last
        self.carry = None  # (angle on the belt, tool pose at its white dot) of the part of this cycle
        self.part_looks = []  # (picture time, X, Y, angle on the belt) of the part before it is picked
        self.j5_pick = None  # joint 5 when the part of this cycle is picked
        self.looks = (None, 0)  # (occupied cells, how often seen in a row) while the robot is idle
        self.counted = None  # occupied cells when the counter was compared with the camera last
        self.next_spot = None  # where the carried part will lie in the box, known after next_route()
        self.place_corners = None  # outline of the box when next_route() was calculated
        self.plan_key, self.plan_result = None, ({}, None)  # last plan_all()
        self.plan_view = None  # (samples, blocks, Placement) of the next cell, for the picture
        self.centre_wait_until = 0.0  # box centre button: the next [XYZ] before this time belongs to it

    def load_tool(self):
        """Measured place of the suction cup (data/tool.json). No file = exactly at the calculated position."""
        try:
            d = JsonFile("tool.json").read()
            tool = float(d["forward"]), float(d["left"])
            if not np.hypot(*tool) <= TOOL_MAX_MM:
                raise ValueError(tool)
            self.arm.tool = tool
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.log(f"File tool.json hỏng ({exc}): KHÔNG bù độ lệch đầu hút")

    def wire(self):
        u = self.ui
        u.cboBoxMode.activated.connect(self.on_mode)  # activated = user only
        u.btnSaveBox.clicked.connect(self.on_save)
        u.btnBoxCentre.clicked.connect(self.on_centre)
        u.btnBoxNew.clicked.connect(self.on_new)
        u.btnCellBack.clicked.connect(lambda: self.set_filled(self.cells.filled - 1))
        u.btnCellSkip.clicked.connect(lambda: self.set_filled(self.cells.filled + 1))
        u.spinPartHeight.valueChanged.connect(self.on_heights)
        u.spinBoxHeight.valueChanged.connect(self.on_heights)
        u.btnDryRun.clicked.connect(self.panel.auto.on_dry_run)

    def forget_part(self):
        self.carry, self.part_looks, self.j5_pick = None, [], None

    def target(self):
        """P6 for the present position of the box. ValueError = not possible."""
        if self.panel.belt.map is None or not self.panel.vision.ready:
            raise ValueError("Chưa khớp tọa độ camera với robot (tab Vật trên băng).")
        if self.ref.mode == "cells":
            return self.placement(self.cells.filled, self.carry).pose
        return self.ref.follow(self.found.corners, self.view())

    def problem(self, since: float = 0.0):
        """Why a part must not be placed now, or None. since: older pictures do not count."""
        if len(self.panel.points.poses) < RoutePlanner.PLACE:
            return f"Chưa có điểm P{RoutePlanner.PLACE}."
        if self.ref.mode == "cells":
            if self.cells.centre is None:
                return "Chưa lấy tâm hộp bằng robot (tab Hộp)."
            if self.cells.height <= 0:
                return "Chưa nhập chiều cao vật (tab Hộp)."
            if self.cells.full:
                return "Hộp đã đầy: thay hộp rồi bấm 'Hộp mới' (tab Hộp)."
        elif self.ref.corners is None:
            return "Chưa lưu vị trí hộp chuẩn: đặt hộp đúng chỗ rồi bấm 'Lưu vị trí hộp chuẩn'."
        elif tuple(self.panel.points.poses[RoutePlanner.PLACE - 1]) != tuple(self.ref.p6):
            return "P6 đã đổi sau khi lưu hộp: kiểm tra lại rồi bấm 'Lưu vị trí hộp chuẩn'."
        if self.panel.camera.thread is None or not self.ui.chkDetect.isChecked():
            return "Camera hoặc phần nhận diện đang tắt nên không kiểm tra được hộp."
        if time.monotonic() - self.found_at > BOX_AGE_S or self.found_at < since:
            return "Không có kết quả mới từ camera nên không kiểm tra được hộp."
        if self.panel.vision.camera_problem:
            return self.panel.vision.camera_problem
        if self.found is None or not self.found.fresh:
            return "Không thấy hộp trắng (không có hộp hoặc bị che)."
        try:
            if self.ref.mode in ("follow", "cells"):
                filling = self.ref.mode == "cells" and self.cells.filled > 0
                if self.found.seen < (BoxCells.PARTLY_SEEN if filling else BoxReference.SAVE_SEEN):
                    return "Hộp trắng bị che một phần, không tính được điểm thả."
                if self.ref.mode == "cells":
                    used = self.occupied(self.found.corners)
                    if used and any(used[self.cells.filled:]):
                        cell = used.index(True, self.cells.filled) + 1
                        return (f"Camera thấy ô {cell} ĐANG CÓ VẬT nhưng ô trước đó còn trống: lấy vật ra."
                                if cell > self.cells.filled + 1 else
                                f"Camera thấy ô {cell} ĐANG CÓ VẬT: lấy vật ra, hoặc bấm 'Bỏ qua 1 ô' (tab Hộp).")
                    return self.plan_all()[1]
                self.panel.auto.plan_route(self.panel.auto.place_at(self.target()))
            else:
                return self.ref.problem(self.found.corners)
        except ValueError as exc:
            return str(exc)
        return None

    def view(self):
        """TableView of the present belt map, or None while the map is missing."""
        if self.panel.belt.map is None or not self.panel.vision.ready:
            return None
        return TableView(json.loads(self.panel.vision.thread.calib_id), self.panel.vision.thread.belt_px, self.panel.belt.map)

    def placement(self, cell: int, carry=None):
        angle, pick = carry or (0.0, self.panel.points.poses[RoutePlanner.PICK - 1])
        view = self.view()
        if view is None:
            raise ValueError("Chưa khớp tọa độ camera với robot (tab Vật trên băng).")
        joints = self.arm.ik(pick, self.arm.HOME_JOINTS)
        offset = self.arm.cup_offset(joints[0]) if joints else (0.0, 0.0)  # the part hangs at the cup, not at the tool
        return self.cells.placement(cell, self.found.corners, view, pick,
                                    self.panel.points.poses[RoutePlanner.PLACE - 1], angle, offset, self.j5_pick)

    def plan_cell(self, cell: int, spots, carry=None):
        """(Placement, spot in the box, steps, samples, blocks) for a part into `cell` while `spots` are occupied."""
        place = self.placement(cell, carry)
        corners, M = self.found.corners, self.view().matrix
        blocks = self.cells.blocks(spots, corners, M, place.pose[2])
        points = list(self.panel.points.poses)
        if carry:
            points[RoutePlanner.PICK - 1] = carry[1]
        try:
            steps, samples = self.panel.speeds.planner().cell_route(
                points, place.pose, self.ui.spinLift.value(), place.carried, blocks,
                self.cells.box_height, BOX_STEPS["cells"])
        except ValueError as exc:
            raise ValueError(f"Ô {cell + 1}: {exc}") from None
        return place, self.cells.spot_of(place, corners, M), steps, samples, blocks

    def plan_all(self):
        """({cell: seconds}, problem or None) for all free cells, one after the other as they will be filled.
        Called for every picture, so the result is kept until something changes."""
        c, u = self.cells, self.ui
        key = (tuple(np.round(self.found.corners / PLAN_PX).ravel()), c.filled, str(c.placed), c.centre, c.height,
               c.box_height, self.arm.use_j5, self.arm.tool, tuple(self.panel.points.poses), id(self.panel.belt.map),
               tuple(s.value() for s in (u.spinLift, u.spinPathStep, u.spinPathSpeed, u.spinSlowSpeed, u.spinJointSpeed)))
        if key != self.plan_key:
            seconds, problem, spots, first = {}, None, list(c.placed), None
            try:
                for cell in range(c.filled, BoxCells.COUNT):
                    place, spot, steps, samples, blocks = self.plan_cell(cell, spots)
                    seconds[cell] = sum(s.seconds for s in steps)
                    spots.append(spot)
                    first = first or (samples, blocks, place)
            except ValueError as exc:
                problem = str(exc)
            self.plan_key, self.plan_result = key, (seconds, problem)
            self.plan_view = first
            u.lblPlan.clear()
            self.refresh_cells()
        return self.plan_result

    def occupied(self, corners, since: float = 0.0):
        """[bool] per cell on the newest picture, None without a picture taken after `since`."""
        camera, view = self.panel.camera.thread, self.view()
        frame, t = camera.full_frame if camera else (None, 0.0)
        if frame is None or view is None or t < since:
            return None
        return self.cells.occupied(frame, corners, view.matrix)

    def next_route(self):
        """Steps for the part that is on the belt or carried now."""
        place, self.next_spot, steps, *_ = self.plan_cell(self.cells.filled, self.cells.placed, self.carry)
        self.place_corners = self.found.corners.copy()
        self.j5_pick = place.carried.j5[0]
        return place.pose, steps

    def part_released(self):
        """Counted just before the valve closes, so a cell is never used twice."""
        self.cells.fill(self.cells.filled + 1, self.next_spot)
        self.cells.save()
        self.refresh_cells()

    def look_at_part(self):
        """Direction and position of the part before it is picked. Returns the problem, or None."""
        pick = self.panel.points.poses[RoutePlanner.PICK - 1]
        near = []
        for p in self.panel.vision.parts:
            if p.dot and p.still:
                x, y = self.panel.belt.map.to_robot(p.x, p.y)
                near.append((float(np.hypot(x - pick[0], y - pick[1])), float(x), float(y), p.dot))
        if not near:
            return "Camera không thấy vật có chấm trắng đứng yên trên băng."
        dist, x, y, dot = min(near)
        if dist > BoxCells.NEAR_P2_MM:
            return f"Vật nằm cách P2 {dist:.0f} mm (cho phép {BoxCells.NEAR_P2_MM:.0f} mm)."
        frame, t = self.panel.camera.thread.full_frame
        if not self.part_looks or t > self.part_looks[-1][0]:
            face = TopFace.around(frame, dot)
            if face is None:
                return "Không thấy rõ 4 cạnh mặt trên của vật nên không đo được góc (bị che, bóng hoặc chói)."
            self.part_looks.append((t, x, y, self.view().belt_angle(face)))
        if len(self.part_looks) < PART_LOOKS:
            return f"Mới đo góc vật được {len(self.part_looks)}/{PART_LOOKS} ảnh."
        x, y = np.mean([look[1:3] for look in self.part_looks], axis=0)
        first = self.part_looks[0][3]
        off = [(look[3] - first + 90) % 180 - 90 for look in self.part_looks]
        if np.ptp(off) > PART_SPREAD_DEG:
            self.part_looks = []
            return f"Góc vật đo không ổn định ({np.ptp(off):.0f}°)."
        angle = float((first + np.mean(off) + 90) % 180 - 90)
        try:
            carry = [angle, self.arm.pose_for_cup((round(float(x), 2), round(float(y), 2), *pick[2:]))]
            self.plan_cell(self.cells.filled, self.cells.placed, carry)
        except ValueError as exc:
            return str(exc)
        self.carry = carry
        self.log("Tự động: hút tại chấm trắng X={:.1f} Y={:.1f}, cách P2 {:.0f} mm, vật xoay {:.1f}° so với băng".format(
            x, y, dist, angle))
        return None

    def count_parts(self):
        """Robot idle: when parts were put in or taken out by hand, the counter follows what the camera sees."""
        if (self.ref.mode != "cells" or self.panel.monitor.running() or self.found is None or not self.found.fresh
                or self.cells.centre is None):
            self.looks = (None, 0)
            return
        used = self.occupied(self.found.corners)
        self.looks = (used, self.looks[1] + 1 if used == self.looks[0] else 1)
        if used is None or self.looks[1] < COUNT_LOOKS or used == self.counted:
            return
        self.counted, n = used, sum(used)
        if used == [i < n for i in range(len(used))] and n != self.cells.filled:  # 1, 2, ... without a gap
            self.log(f"Camera đếm lại vật trong hộp: {n}/{BoxCells.COUNT} (trước đó đếm {self.cells.filled})")
            self.set_filled(n)

    def placed_text(self, cell: int) -> str:
        return self.placed_check(cell)[1]

    def placed_check(self, cell: int):
        """(stands well, text) for the part in cell 0, 1, ... on the newest picture."""
        camera, view = self.panel.camera.thread, self.view()
        frame = camera.full_frame[0] if camera else None
        corners = self.found.corners if self.found is not None else self.place_corners
        if frame is None or view is None or corners is None:
            return False, "không có ảnh để đo"
        off = self.cells.off_centre(frame, corners, view.matrix)[cell]
        if off is None:
            return False, "không thấy chấm trắng: vật nghiêng, đổ hoặc lệch nhiều"
        good = bool(np.hypot(*off) <= BoxCells.OFF_CENTRE_MM)
        text = ("đúng chỗ" if good else "LỆCH NHIỀU") + ", lệch X{:+.0f} Y{:+.0f} mm".format(*off)
        return good, text + (f", xoay {turn:+.0f}°" if (turn := self.cells.turned(frame, corners, view.matrix, cell)) is not None else "")

    def set_filled(self, n: int):
        self.cells.fill(n)
        self.cells.save()
        self.refresh_cells()

    def on_new(self):
        if self.panel.auto.state is None and self.confirm("Hộp mới", "Hộp đang TRỐNG, bắt đầu lại từ ô 1?"):
            self.set_filled(0)

    def on_heights(self, *_):
        self.cells.height, self.cells.box_height = self.ui.spinPartHeight.value(), self.ui.spinBoxHeight.value()
        self.cells.save()
        self.panel.auto.refresh_route()  # other heights above the box -> also switches a running automatic mode off

    def on_centre(self):
        """The tool stands over the box centre: the next [XYZ] becomes the centre."""
        if self.panel.monitor.running() or self.clear is None or self.view() is None or not self.panel.monitor.frame_ok():
            return
        if self.confirm("Tâm hộp", "Tâm đầu hút đang ở ngay trên TÂM hộp, và hộp chưa bị dời từ lúc camera thấy rõ?"):
            self.centre_wait_until = time.monotonic() + MAP_REPLY_S
            self.panel.link.send("XYZ")

    def on_centre_pose(self, x: float, y: float):
        self.centre_wait_until = 0.0
        if self.clear is None or self.view() is None or not all(np.isfinite((x, y))):
            return
        guess = self.view().estimate_box_centre(self.clear)
        off = float(np.hypot(x - guess[0], y - guess[1]))
        if off > BoxCells.TEACH_MAX_MM:
            QMessageBox.warning(self.ui, "Tâm hộp", f"Robot ở X={x:.0f} Y={y:.0f}, nhưng camera thấy tâm hộp khoảng "
                                f"X={guess[0]:.0f} Y={guess[1]:.0f} (cách {off:.0f} mm). Chưa lưu.")
            return
        self.panel.auto.disarm("lấy lại tâm hộp")
        self.cells.centre, self.cells.corners = (round(x, 2), round(y, 2)), self.clear.copy()
        self.cells.save()
        self.log(f"Đã lưu tâm hộp X={x:.1f} Y={y:.1f} (camera ước tính lệch {off:.0f} mm)")
        self.refresh_cells()
        self.refresh_ref()

    def refresh_cells(self):
        """Centre and cells of the box: text in the tab, outlines on the picture."""
        u, view = self.ui, self.view()
        M = view.matrix if view else None
        idle = self.panel.auto.state is None
        u.btnBoxCentre.setEnabled(idle and M is not None and self.clear is not None and self.panel.link.serial.isOpen())
        for b in (u.btnBoxNew, u.btnCellBack, u.btnCellSkip):
            b.setEnabled(idle)
        if self.plan_view and u.lblPlan.isVisible() and u.lblPlan.pixmap().deviceIndependentSize().toSize() != u.lblPlan.size():
            PlanView.draw(u.lblPlan, *self.plan_view)
        u.btnDryRun.setEnabled(idle and self.ref.mode == "cells" and self.panel.link.serial.isOpen())
        used = self.occupied(self.found.corners) if self.found is not None and idle else None
        hint = None
        drawn, title, lines = [], "HOP", [f"Đã dùng {self.cells.filled}/{BoxCells.COUNT} ô"
                                      + (f", camera thấy {sum(used)} vật trong hộp" if used else "")]
        if self.found is None:
            centre = "Tâm hộp: camera chưa thấy hộp"
        elif M is None:
            centre = "Tâm hộp: chưa khớp tọa độ camera với robot (tab Vật trên băng)"
        else:
            corners = self.found.corners
            drawn = [(poly, i + 1, i < self.cells.filled) for i, (poly, _) in enumerate(self.cells.layout(corners, M))]
            try:
                if self.cells.centre is None:
                    x, y = view.estimate_box_centre(corners)
                    centre = f"Tâm hộp: khoảng X={x:.0f} Y={y:.0f} mm (camera ước tính, có thể sai vài cm)"
                    title = f"HOP ~({x:.0f},{y:.0f})"
                else:
                    x, y = self.cells.centre_now(corners, M)
                    centre = f"Tâm hộp: X={x:.1f} Y={y:.1f} mm"
                    title = f"HOP R({x:.0f},{y:.0f})"
                for i, (_, px) in enumerate(self.cells.layout(corners, M)):
                    dx, dy = M @ (px - corners.mean(axis=0))
                    lines.append(f"Ô {i + 1}: X={x + dx:.1f} Y={y + dy:.1f}" + ("  (đếm là có vật, camera thấy TRỐNG)" if i < self.cells.filled and used and not used[i] else
                                                                              f"  CÓ VẬT: {self.placed_text(i)}" if used and used[i] else
                                                                              "  (đã có vật)" if i < self.cells.filled else
                                                                              f"  ~{self.plan_result[0][i]:.0f} giây" if i in self.plan_result[0] else ""))
                    if len(self.panel.points.poses) >= RoutePlanner.PLACE:
                        problem = self.cells.reach_problem(i, x + dx, y + dy, *self.panel.points.poses[RoutePlanner.PLACE - 1][2:])
                        if problem:
                            lines[-1] += "  NGOÀI TẦM"
                            hint = problem
                if hint:
                    lines.append(hint)
            except ValueError as exc:
                centre = f"Tâm hộp: {exc}"
        u.lblBoxCentre.setText(centre)
        u.lblCells.setText("\n".join(lines))
        if self.panel.camera.thread:
            self.panel.camera.thread.box_cells, self.panel.camera.thread.box_title = drawn, title

    def on_mode(self, index: int):
        self.ref.mode = BoxReference.MODES[index]
        self.ref.save()
        self.panel.auto.refresh_route()  # other steps -> also switches a running automatic mode off

    def on_save(self):
        if not self.can_save():
            return
        if not self.confirm("Hộp chuẩn", "Hộp đang nằm đúng chỗ, robot thả tại P6 sẽ rơi vào trong hộp?"):
            return
        if not self.can_save():  # the dialog runs an event loop
            self.log("Hộp trắng không còn thấy rõ -> chưa lưu")
            return
        self.panel.auto.disarm("lưu lại vị trí hộp")
        self.ref.corners, self.ref.p6 = self.found.corners.copy(), tuple(self.panel.points.poses[RoutePlanner.PLACE - 1])
        self.ref.save()
        self.log("Đã lưu vị trí hộp chuẩn cho P6")
        self.refresh_ref()

    def can_save(self) -> bool:
        return (self.found is not None and self.found.fresh and self.found.seen >= BoxReference.SAVE_SEEN
                and time.monotonic() - self.found_at < BOX_AGE_S
                and len(self.panel.points.poses) >= RoutePlanner.PLACE and self.panel.auto.state is None)

    def refresh_ref(self):
        self.ui.btnSaveBox.setEnabled(self.can_save())
        problem = None if self.ref.mode == "off" else self.problem()
        text, colour = ("Tắt kiểm tra: robot vẫn thả tại P6 dù không có hộp.", "#bf5500") if self.ref.mode == "off" else \
            (f"CHƯA ĐƯỢC: {problem}", "#c62828") if problem else ("Hộp: SẴN SÀNG", "#2e7d32")
        if problem is None and self.ref.mode == "cells":
            text += f", ô tiếp theo: {self.cells.filled + 1}/{BoxCells.COUNT}"
        elif problem is None and self.ref.mode == "follow":
            text += ", sẽ thả tại X={:.1f} Y={:.1f}".format(*self.target())
        if text != self.ui.lblBoxRef.text():
            self.ui.lblBoxRef.setText(text)
            self.ui.lblBoxRef.setStyleSheet(f"font-weight: bold; color: {colour};")

    def on_found(self, box, t: float):
        if self.panel.vision.thread is None or self.panel.vision.thread.source is None:
            return
        self.found, self.found_at = box, t
        if box is not None and box.fresh and box.seen >= BoxReference.SAVE_SEEN:
            self.clear = box.corners.copy()
        self.count_parts()
        self.refresh_cells()
        if box is None:
            text = "Hộp trắng: không thấy (không có hộp, hoặc tay robot đang che nhiều)"
        else:
            shape = BoxShape(box.corners)
            text = (f"Hộp trắng: {shape.long_px * shape.MM_PER_PX:.0f}×{shape.short_px * shape.MM_PER_PX:.0f} mm, "
                    f"thấy {box.seen:.0%} viền")
            if self.ref.corners is not None:
                try:
                    _, dist, turn = self.ref.moved(box.corners)
                    text += f", lệch {dist:.0f} mm / {turn:.0f}° so với vị trí đã lưu"
                except ValueError:
                    text += ", viền chưa rõ"
        self.ui.lblBox.setText(text)
        self.refresh_ref()
