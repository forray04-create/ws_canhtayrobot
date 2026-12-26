"""Size and position of the white box on the picture."""
import math

import numpy as np


class BoxShape:
    BOX_MM = (160.0, 120.0)     # outside, measured with a ruler
    MM_PER_PX = 1.16            # box 139 x 102 px on the 1280x720 picture
    SIZE_TOL = 0.07             # other size than the reference = badly seen or another box

    def __init__(self, corners):
        """corners: 4 x 2 pixels in order around the box."""
        self.corners = c = np.asarray(corners, float)
        a, b = c[1] - c[0], c[2] - c[1]
        if np.linalg.norm(a) < np.linalg.norm(b):
            a, b = b, a
        self.centre = c.mean(axis=0)
        self.long_px, self.short_px = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        self.direction = math.degrees(math.atan2(a[1], a[0])) % 180     # of the long side

    def moved_from(self, ref: "BoxShape"):
        """(displacement px, distance mm, turn deg). ValueError when the outline does not fit the reference."""
        if (abs(self.long_px / ref.long_px - 1) > self.SIZE_TOL
                or abs(self.short_px / ref.short_px - 1) > self.SIZE_TOL):
            raise ValueError("Viền hộp không rõ (bị che?) hoặc không phải hộp đã lưu.")
        move = self.centre - ref.centre
        return move, float(np.linalg.norm(move)) * self.MM_PER_PX, (self.direction - ref.direction + 90) % 180 - 90

    def inner(self, size_mm):
        """(centre px, long half axis px, short half axis px) of an area `size_mm` in the middle of the box."""
        c = self.corners
        a, b = (c[1] + c[2] - c[0] - c[3]) / 4, (c[2] + c[3] - c[0] - c[1]) / 4
        if np.linalg.norm(a) < np.linalg.norm(b):
            a, b = b, a
        return self.centre, a * size_mm[0] / self.BOX_MM[0], b * size_mm[1] / self.BOX_MM[1]
