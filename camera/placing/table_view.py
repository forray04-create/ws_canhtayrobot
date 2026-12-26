"""What the camera knows about the table beside the belt."""
import numpy as np

from placing.belt_map import BeltMap
from placing.box_shape import BoxShape


class TableView:
    FOCAL_PX = 900.0            # BRIO at 1280 x 720, roughly; only for the estimate of the box centre

    def __init__(self, H, belt_px, belt_map: BeltMap):
        """H: belt calibration (picture -> belt mm), belt_px: a pixel in the middle of the belt."""
        self.H, self.belt_map = np.asarray(H, float), belt_map
        at = np.asarray(belt_px, float)
        J = np.column_stack([(self.to_belt(at + d) - self.to_belt(at - d)) / 100 for d in ((50, 0), (0, 50))])
        U, _, Vt = np.linalg.svd(belt_map.R @ J)
        # 2 x 2: displacement on the picture (px) -> robot X, Y (mm). Direction from the belt map, scale from the box.
        self.matrix = U @ Vt * BoxShape.MM_PER_PX

    def to_belt(self, p):
        q = self.H @ (p[0], p[1], 1.0)
        return q[:2] / q[2]

    def belt_angle(self, face):
        """Long side of a TopFace.fit() result against belt X, deg."""
        (u, v), (long, _), angle = face
        d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * long / 2
        x, y = self.to_belt((u + d[0], v + d[1])) - self.to_belt((u - d[0], v - d[1]))
        return float((np.degrees(np.arctan2(y, x)) + 90) % 180 - 90)

    def estimate_box_centre(self, corners):
        """Robot X, Y of the box centre from the camera alone, good to a few cm."""
        K = np.array([[self.FOCAL_PX, 0, 640], [0, self.FOCAL_PX, 360], [0, 0, 1.0]])
        A = np.linalg.inv(K) @ np.linalg.inv(self.H)
        A *= 2 * np.sign(A[2, 2]) / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
        under = -np.linalg.solve(np.column_stack([A[:, 0], A[:, 1], np.cross(A[:, 0], A[:, 1])]), A[:, 2])[:2]
        px = BoxShape(corners).centre
        p = self.to_belt(px)
        belt_mm = np.mean([np.linalg.norm(self.to_belt(px + d) - p) for d in ((1, 0), (0, 1))])
        k = BoxShape.MM_PER_PX / belt_mm        # the box is farther from the camera than the belt
        m = self.belt_map
        q = m.R @ (k * (p - under) + m.scale * under) + m.t
        return float(q[0]), float(q[1])
