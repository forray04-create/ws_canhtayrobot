"""Belt coordinates (camera) -> robot X, Y, from positions measured by both.

Each pair is (belt x, belt y, robot x, robot y) in mm: the camera measured a standing part, then the tool
was moved over the white dot (centre) of the same part. The map is a rotation + shift + scale, plus a
mirror when the two frames have opposite handedness: the pairs decide that, it is not assumed.

Why a scale: the calibration is for the belt surface, the dot is on top of the part and so closer to the
camera. That enlarges all distances by the same factor. The pairs must therefore be taken with a part of
the same height as the parts that are picked.
"""
import math
from dataclasses import dataclass

import numpy as np

from common.storage import JsonFile
from robot.arm import RobotArm


@dataclass
class BeltMap:
    R: np.ndarray       # 2 x 2 rotation (or rotation + mirror)
    t: np.ndarray
    errors: list        # mm, one per pair
    scale: float        # robot distances / belt distances, should be close to 1

    MIN_PAIRS = 3
    MIN_SPREAD_MM = 80.0    # the two pairs farthest apart; closer pairs give an inaccurate rotation
    SCALE_RANGE = (0.85, 1.08)  # above 1 is only measuring error; 0.85 = a very tall part
    MAX_ERROR_MM = 4.0      # a pair farther off than this = part moved, wrong centre or wrong reading

    def to_robot(self, x, y):
        p = self.scale * (self.R @ (x, y)) + self.t
        return float(p[0]), float(p[1])

    @classmethod
    def _fit(cls, b, r, mirror):
        bc, rc = b.mean(0), r.mean(0)
        U, S, Vt = np.linalg.svd((b - bc).T @ (r - rc))
        want = -1.0 if mirror else 1.0
        D = np.diag([1.0, want * np.sign(np.linalg.det(Vt.T @ U.T) or 1.0)])
        R = Vt.T @ D @ U.T
        scale = float(np.sum(S * np.diag(D)) / np.sum((b - bc) ** 2))
        err = np.linalg.norm(scale * (b - bc) @ R.T + rc - r, axis=1)
        return cls(R, rc - scale * R @ bc, err.tolist(), scale)

    @classmethod
    def solve(cls, pairs):
        """[(bx, by, rx, ry)] -> BeltMap. ValueError (message for the operator) when it cannot be trusted."""
        if len(pairs) < cls.MIN_PAIRS:
            raise ValueError(f"Cần thêm {cls.MIN_PAIRS - len(pairs)} điểm (nên lấy 4 điểm).")
        a = np.array(pairs, float)
        b, r = a[:, :2], a[:, 2:]
        if max(math.dist(p, q) for p in b for q in b) < cls.MIN_SPREAD_MM:
            raise ValueError(f"Các điểm quá gần nhau: cần 2 điểm cách nhau ít nhất {cls.MIN_SPREAD_MM:.0f} mm dọc băng.")
        good, other = sorted((cls._fit(b, r, m) for m in (False, True)), key=lambda m: sum(e * e for e in m.errors))
        worst = max(range(len(pairs)), key=lambda i: good.errors[i])
        if good.errors[worst] > cls.MAX_ERROR_MM:
            raise ValueError(f"Các điểm không khớp nhau, lệch nhất là điểm {worst + 1} ({good.errors[worst]:.1f} mm). "
                             "Xóa điểm sai rồi lấy lại.")
        if not cls.SCALE_RANGE[0] <= good.scale <= cls.SCALE_RANGE[1]:
            raise ValueError(f"Khoảng cách giữa các điểm của robot và camera không hợp (tỉ lệ {good.scale:.2f}). Hãy lấy lại.")
        rms = lambda m: math.sqrt(sum(e * e for e in m.errors) / len(m.errors))
        if rms(other) < rms(good) + 5.0:
            raise ValueError("Các điểm gần như thẳng hàng: lấy thêm điểm lệch sang mép trái và mép phải của băng.")
        return good


class BeltMapFile(JsonFile):
    """The measured pairs, valid for one belt calibration."""
    CENTRE = "dot"      # how the part centre was measured; pairs saved with another method are useless

    def __init__(self, arm: RobotArm):
        super().__init__("belt_robot.json")
        self.arm = arm

    def load(self):
        """(calibration id, pairs) as saved, or (None, [])."""
        try:
            d = self.read()
            pairs = [tuple(float(v) for v in p) for p in d["pairs"]]
            if all(len(p) == 4 and all(math.isfinite(v) for v in p) for p in pairs):
                if d.get("centre") != self.CENTRE:
                    return d["calib"], []
                if d.get("j1_sign") != self.arm.J1_SIGN:  # saved before the sign of joint 1 was corrected
                    pairs = [(bx, by, *self.arm.mirror_y(rx, ry)) for bx, by, rx, ry in pairs]
                return d["calib"], pairs
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None, []

    def save(self, calib, pairs):
        self.write({"j1_sign": self.arm.J1_SIGN, "centre": self.CENTRE, "calib": calib, "pairs": pairs})
