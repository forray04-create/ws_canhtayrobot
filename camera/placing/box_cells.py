"""The white box in robot coordinates, divided into cells for the parts.

Centre: the camera alone knows it only to a few cm (the box stands lower than the calibrated belt). So the
tool is moved over the real centre once; after that the camera only measures how far the box was moved.

Cells: 160 x 120 mm outside would hold eight 60 x 40 mm parts without any gap. The walls take some of it and
the parts need gaps: 2 x 2 cells, the 60 mm side along the 160 mm side. Joint 1 turns a part along with the arm;
joint 5 turns it back, so that it stands parallel to the box however it lay on the belt.
"""
import math
from dataclasses import dataclass

import numpy as np

from common.storage import JsonFile
from placing.box_reference import BoxReference
from placing.box_shape import BoxShape
from placing.table_view import TableView
from robot.arm import RobotArm
from robot.pack_planner import Block, CarriedPart
from vision.box_vision import AREA
from vision.dot_finder import DotFinder
from vision.top_face import TopFace


@dataclass(frozen=True)
class Placement:
    """Where a part goes."""
    pose: tuple         # tool: X, Y, Z, BETA
    centre: tuple       # part centre, robot X, Y
    angle: float        # long side of the part, deg, robot frame
    carried: CarriedPart


class BoxCells(JsonFile):
    """Touched centre, parts in the box and heights (survive a restart), and the cell positions."""
    PART_MM = (60.0, 40.0)
    PART_HEIGHT, BOX_HEIGHT = 60.0, 60.0    # start values, both can be changed in the tab
    PART_GAP_MM, RIM_GAP_MM = 3.0, 1.0      # smallest distance to other parts / to the wall on the way down
    WALL_MM = 3.0               # assumed thickness of the box wall
    COLS, ROWS = 2, 2           # along the long side, along the short side
    COUNT = COLS * ROWS
    SPOT_MM = (42.5, 32.5)      # part centre from the box centre (long, short side), measured on 2026-12-24 with
                                # four parts that the user had put into the corners
    WALL_GAP_MM = 2.0           # a turned part keeps this distance to the wall ...
    SHIFT_MAX_MM = 8.0          # ... by moving at most this far towards the middle of the box
    LOOK_PX, WHITE_X = (12, 8), 1.5     # occupied(): half size of the looked at area; the floor is this much brighter than the table
    BELOW_CAMERA_PX, TOP_SHIFT = np.array((572.0, 400.0)), 0.04  # point under the camera; see off_centre()
    PARTLY_SEEN = 0.6           # enough of the outline once parts stand in the box and hide its rim
    NEAR_P2_MM = 35.0           # the white dot must lie this close to P2; the tool then goes to the dot
    DOT_PX = (24, 16)           # half size of the area in which the dot of a part in a cell is searched
    OFF_CENTRE_MM = 8.0         # a part farther than this from its planned place is reported
    TEACH_MAX_MM = 60.0         # plausibility: touched centre against the camera estimate
    INNER = (BoxShape.BOX_MM[0] - 2 * WALL_MM, BoxShape.BOX_MM[1] - 2 * WALL_MM)
    CELL_MM = (INNER[0] / COLS, INNER[1] / ROWS)

    def __init__(self, arm: RobotArm):
        super().__init__("box_cells.json")
        self.arm = arm
        self.centre = self.corners = None
        self.filled, self.height, self.box_height = 0, self.PART_HEIGHT, self.BOX_HEIGHT
        self.placed = []            # per used cell: (right, forward, deg) in the frame of the box, None = not known
        try:
            d = self.read()
            self.filled = min(max(int(d["filled"]), 0), self.COUNT)
            self.height = max(float(d["height"]), 0.0)
            self.box_height = max(float(d.get("box_height", self.BOX_HEIGHT)), 0.0)
            placed = [None if p is None else tuple(float(v) for v in p) for p in d.get("placed", [])]
            if all(p is None or len(p) == 3 and np.isfinite(p).all() for p in placed):
                self.placed = placed
            self.fill(self.filled)
            if d.get("centre") is not None and d.get("j1_sign") == arm.J1_SIGN:
                centre, corners = np.array(d["centre"], float), np.array(d["corners"], float)
                if (centre.shape == (2,) and corners.shape == (4, 2)
                        and np.isfinite(centre).all() and np.isfinite(corners).all()):
                    self.centre, self.corners = tuple(centre.tolist()), corners
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError):
            self.filled = self.COUNT            # unreadable: never place onto a part that may be there

    def save(self):
        self.write({"j1_sign": self.arm.J1_SIGN, "filled": self.filled, "height": self.height, "box_height": self.box_height,
                    "placed": self.placed, "centre": self.centre,
                    "corners": None if self.corners is None else np.round(self.corners, 2).tolist()})

    def fill(self, n: int, spot=None):
        """n cells are used now; spot: where the newest part lies, see spot_of()."""
        self.filled = min(max(n, 0), self.COUNT)
        self.placed = (self.placed + [None] * self.COUNT)[:self.filled]
        if spot and self.filled:
            self.placed[-1] = spot

    @property
    def full(self) -> bool:
        return self.filled >= self.COUNT

    def layout(self, corners, M):
        """[(4 x 2 pixel outline, centre px)] in filling order: far from the robot first, then +X first."""
        c, a, b = BoxShape(corners).inner(self.INNER)
        if (M @ a)[0] < 0:
            a = -a
        if (M @ b)[1] < 0:
            b = -b
        # real mm: the outline on the picture is up to 4 % too large or small, that must not push parts into the wall
        da, db = (v * spot / np.linalg.norm(M @ v) for v, spot in zip((a, b), self.SPOT_MM))
        out = []
        for row in reversed(range(self.ROWS)):
            for col in reversed(range(self.COLS)):
                at = lambda i, j: c + a * (2 * i / self.COLS - 1) + b * (2 * j / self.ROWS - 1)
                out.append((np.array([at(col, row), at(col + 1, row), at(col + 1, row + 1), at(col, row + 1)]),
                            c + da * (2 * col - 1) + db * (2 * row - 1)))
        return out

    def occupied(self, frame, corners, M):
        """For every cell: does something dark stand on its white floor? (parts: 0.07-0.12 white, empty: 1.0)"""
        x0, y0, x1, y1 = AREA
        table = float(np.median(frame[y0:y1:4, x0:x1:4].max(axis=2)))
        out = []
        for _, (u, v) in self.layout(corners, M):
            u, v, (w, h) = int(round(u)), int(round(v)), self.LOOK_PX
            floor = frame[v - h:v + h + 1, u - w:u + w + 1].max(axis=2)
            out.append(bool((floor < self.WHITE_X * table).mean() > 0.5))
        return out

    def off_centre(self, frame, corners, M):
        """For every cell: robot (dx, dy) in mm from the planned place (a turned part is planned beside the middle
        of its cell) to the white dot, None = no dot there."""
        return [tuple(float(v) for v in M @ (np.array(dot) - seen)) if dot else None
                for seen, dot in (self.find_dot(frame, corners, M, k) for k in range(self.COUNT))]

    def find_dot(self, frame, corners, M, cell):
        """(pixel where the dot of the part in this cell should be, pixel where it is or None)"""
        middle, (w, h) = self.layout(corners, M)[cell][1], self.DOT_PX
        if cell < len(self.placed) and self.placed[cell]:
            a, b = self.frame(corners, M)
            middle = BoxShape(corners).centre + np.linalg.solve(M, a * self.placed[cell][0] + b * self.placed[cell][1])
        seen = middle + self.TOP_SHIFT * (middle - self.BELOW_CAMERA_PX)  # the top is closer to the camera than the rim
        return seen, DotFinder().find(frame, seen + np.array([(-w, -h), (w, -h), (w, h), (-w, h)], float))

    def turned(self, frame, corners, M, cell):
        """Angle of the part in this cell against the long side of the box, deg, robot frame (+ = CCW from above);
        None = not measurable. Good to about 2 deg."""
        dot = self.find_dot(frame, corners, M, cell)[1]
        face = dot and TopFace.around(frame, dot, hidden=1)
        if not face:
            return None
        angle = math.radians(face[2])
        d, a = M @ (math.cos(angle), math.sin(angle)), self.frame(corners, M)[0]
        return (math.degrees(math.atan2(d[1], d[0]) - math.atan2(a[1], a[0])) + 90) % 180 - 90

    def frame(self, corners, M):
        """Unit vectors of the box in robot X, Y: along the long side (towards +X), along the short side (+Y)."""
        _, a, b = BoxShape(corners).inner(self.INNER)
        a, b = (M @ v / np.linalg.norm(M @ v) for v in (a, b))
        return (a if a[0] > 0 else -a), (b if b[1] > 0 else -b)

    def spot_of(self, placement: Placement, corners, M):
        """The part relative to the box, so that it stays known when the box is moved."""
        a, b = self.frame(corners, M)
        d = np.array(placement.centre) - self.centre_now(corners, M)
        return (round(float(d @ a), 2), round(float(d @ b), 2),
                round(placement.angle - math.degrees(math.atan2(a[1], a[0])), 2))

    def blocks(self, spots, corners, M, release_z):
        """Parts at `spots` (cells 1, 2, ...; None = middle of the cell) and the walls, for the collision check."""
        c, (a, b) = self.centre_now(corners, M), self.frame(corners, M)
        turn, floor = math.degrees(math.atan2(a[1], a[0])), release_z - self.height
        middle, layout, out = BoxShape(corners).centre, self.layout(corners, M), []
        for k, spot in enumerate(spots):
            x, y = c + (M @ (layout[k][1] - middle) if spot is None else a * spot[0] + b * spot[1])
            out.append(Block(f"vật ở ô {k + 1}", float(x), float(y), turn + (spot[2] if spot else 0.0), self.PART_MM,
                             floor + self.height, self.PART_GAP_MM))
        (long, short), t = BoxShape.BOX_MM, self.WALL_MM
        for d, size in ((a * (long - t) / 2, (t, short)), (-a * (long - t) / 2, (t, short)),
                        (b * (short - t) / 2, (long, t)), (-b * (short - t) / 2, (long, t))):
            x, y = c + d
            out.append(Block("thành hộp", float(x), float(y), turn, size, floor + self.box_height, self.RIM_GAP_MM))
        return out

    def centre_now(self, corners, M):
        """Touched centre + displacement of the box since then."""
        move, dist, turn = BoxShape(corners).moved_from(BoxShape(self.corners))
        if dist > BoxReference.FOLLOW_MM or abs(turn) > BoxReference.FOLLOW_DEG:
            raise ValueError(f"Hộp bị dời quá xa so với lúc lấy tâm: {dist:.0f} mm, xoay {turn:.0f}°. Hãy lấy lại tâm hộp.")
        return np.array(self.centre) + M @ move

    def reach_problem(self, cell, x, y, z, beta):
        """Why the tool cannot stand at the cell (with the way to move the box), or None."""
        if self.arm.ik((x, y, z, beta), self.arm.HOME_JOINTS):
            return None
        turn = math.degrees(math.atan2(y, x))
        for limit, way in ((self.arm.MAX_DEG[0], 1), (self.arm.MIN_DEG[0], -1)):
            if (turn - limit) * way > 0 and y * way > 0:
                move = y / math.tan(math.radians(limit - 5 * way)) - x      # reserve: parts do not lie exactly at P2
                return f"Ô {cell + 1}: J1 phải quay {turn:.0f}°, giới hạn {limit:.0f}°. Dời hộp khoảng {move:.0f} mm về phía X+ của robot."
        return f"Ô {cell + 1} ngoài tầm với của robot: dời hộp lại gần robot hơn."

    def target(self, *args, **kwargs):
        """Tool pose of placement()."""
        return self.placement(*args, **kwargs).pose

    def placement(self, cell, corners, view: TableView, pick, p6, belt_angle=0.0, offset=(0.0, 0.0), j5_pick=None) -> Placement:
        """Where the part has to go to stand in `cell`. ValueError (Vietnamese) when it does not fit.

        belt_angle: long side of the part on the belt, degrees against belt X (0 = along the belt).
        offset: part centre minus tool position when it is picked, robot X, Y in mm.
        j5_pick: joint 5 when it was picked, None = not picked yet.
        """
        M = view.matrix
        centre, *half_axes = BoxShape(corners).inner(self.INNER)
        c = self.centre_now(corners, M)
        want = c + M @ (self.layout(corners, M)[cell][1] - centre)
        z, beta = p6[2], p6[3]
        j0, j1 = self.arm.ik(pick, self.arm.HOME_JOINTS), self.arm.ik((*want, z, beta), self.arm.HOME_JOINTS)
        if j1 is None:
            raise ValueError(self.reach_problem(cell, *want, z, beta))
        if j0 is None:
            raise ValueError("P2 ngoài tầm với của robot.")
        turn = math.radians(j1[0] - j0[0])          # joint 1 turns the part together with the arm
        d = view.belt_map.R @ (math.cos(math.radians(belt_angle)), math.sin(math.radians(belt_angle)))
        part = math.atan2(d[1], d[0]) + turn
        axes = [M @ v / np.linalg.norm(M @ v) for v in half_axes]
        straight = (math.degrees(math.atan2(axes[0][1], axes[0][0]) - part) + 90) % 180 - 90    # a part turned by 180 deg is the same
        j5 = self.arm.j5_angles(straight, j5_pick)
        spin = math.radians(self.arm.J5_TURN * (j5[1] - j5[0]))     # joint 5; not all of `straight` at its limit
        turn, part = turn + spin, part + spin
        for axis, inner, spot in zip(axes, self.INNER, self.SPOT_MM):
            cos = abs(math.cos(part) * axis[0] + math.sin(part) * axis[1])
            need = self.PART_MM[0] * cos + self.PART_MM[1] * math.sqrt(max(1 - cos * cos, 0.0))
            shift = max(0.0, need / 2 + self.WALL_GAP_MM - (inner / 2 - spot))
            if shift > self.SHIFT_MAX_MM:
                off = (math.degrees(part - math.atan2(axes[0][1], axes[0][0])) + 90) % 180 - 90
                raise ValueError(f"Vật sẽ nằm lệch {off:.0f}° trong ô {cell + 1} nên không vừa. "
                                 "Đặt cạnh 60 mm của vật dọc theo băng tải.")
            want = want - axis * shift * np.sign((want - c) @ axis)
        cs, sn = math.cos(turn), math.sin(turn)
        ox, oy = offset
        x, y = round(float(want[0] - cs * ox + sn * oy), 2), round(float(want[1] - sn * ox - cs * oy), 2)
        problem = self.reach_problem(cell, x, y, z, beta)
        if problem:
            raise ValueError(problem)
        return Placement((x, y, z, beta), (float(want[0]), float(want[1])), math.degrees(part),
                         CarriedPart((*self.PART_MM, self.height), math.degrees(part - turn), ox, oy, j5))
