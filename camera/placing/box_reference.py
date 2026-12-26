"""Is the white box where it stood when P6 was taught, and where must the part go when it is not?

Only the DISPLACEMENT of the box on the picture is used, never its absolute position: the belt calibration
is for the height of the belt and is inaccurate next to it. The scale comes from the known box size.
"""
import numpy as np

from common.storage import JsonFile
from placing.box_shape import BoxShape
from placing.table_view import TableView
from robot.arm import RobotArm


class BoxReference(JsonFile):
    MODES = ("check", "follow", "off", "cells")  # order of cboBoxMode
    SAVE_SEEN = 0.9                         # share of the outline needed to save, and to follow the box
    CHECK_MM, CHECK_DEG = 10.0, 5.0         # "check": the box counts as not moved
    FOLLOW_MM, FOLLOW_DEG = 60.0, 10.0      # "follow": farther / turned more = stop
    CENTRE_MAX_MM = 100.0                   # plausibility: P6 lies inside the box also according to the belt map

    def __init__(self, arm: RobotArm):
        super().__init__("box_ref.json")
        self.arm = arm
        self.mode, self.corners, self.p6 = self.MODES[0], None, None    # p6: P6 when the box was saved
        try:
            d = self.read()
            self.mode = d["mode"] if d["mode"] in self.MODES else self.MODES[0]
            if d.get("corners") is None:
                return
            corners, p6 = np.array(d["corners"], float), tuple(float(v) for v in d["p6"])
            if corners.shape == (4, 2) and np.isfinite(corners).all() and len(p6) == 4:
                if d.get("j1_sign") != arm.J1_SIGN:  # saved before the sign of joint 1 was corrected
                    p6 = tuple(round(v, 2) for v in (*arm.mirror_y(*p6[:2]), *p6[2:]))  # rounded like the points
                self.corners, self.p6 = corners, p6
            else:
                self.mode = self.MODES[0]
        except (OSError, ValueError, TypeError, KeyError):
            self.mode = self.MODES[0]

    def save(self):
        self.write({"j1_sign": self.arm.J1_SIGN, "mode": self.mode, "p6": self.p6,
                    "corners": None if self.corners is None else np.round(self.corners, 2).tolist()})

    def moved(self, corners):
        """(displacement px, distance mm, turn deg) since the box was saved."""
        return BoxShape(corners).moved_from(BoxShape(self.corners))

    def problem(self, corners):
        """"check": why the box does not count as standing in its place, or None."""
        _, dist, turn = self.moved(corners)
        if dist > self.CHECK_MM or abs(turn) > self.CHECK_DEG:
            return f"Hộp trắng bị dời {dist:.0f} mm, xoay {turn:.0f}° so với vị trí đã lưu."
        return None

    def follow(self, corners, view: TableView):
        """P6 moved together with the box."""
        guess = np.array(view.belt_map.to_robot(*view.to_belt(BoxShape(self.corners).centre)))
        if np.linalg.norm(guess - self.p6[:2]) > self.CENTRE_MAX_MM:
            raise ValueError("Khớp tọa độ camera - robot không hợp với P6: hãy lấy lại các điểm khớp.")
        move, dist, turn = self.moved(corners)
        if dist > self.FOLLOW_MM or abs(turn) > self.FOLLOW_DEG:
            raise ValueError(f"Hộp bị dời quá xa: {dist:.0f} mm, xoay {turn:.0f}° "
                             f"(cho phép {self.FOLLOW_MM:.0f} mm, {self.FOLLOW_DEG:.0f}°).")
        dx, dy = view.matrix @ move
        return round(self.p6[0] + dx, 2), round(self.p6[1] + dy, 2), self.p6[2], self.p6[3]
