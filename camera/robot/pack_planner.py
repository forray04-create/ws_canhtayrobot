"""Trajectory that puts a part into one cell of the box without touching what is already there.

    HOME -> P2 (suction) -> P3 -> P4 -> joint 5 turns the part straight -> above the cell -> straight down -> release -> straight up -> P4 -> HOME

P5 is not needed: P4 -> above the cell is one straight line. Afterwards the whole trajectory is checked in small
pieces: the carried part, and later the empty tool, against the parts in the box and the walls of the box.
"""
import math
from dataclasses import dataclass

from robot.planner import RouteBuilder, RoutePlanner


@dataclass(frozen=True)
class Block:
    """A box standing upright, seen from above: centre, direction of the long side (deg), size, height of the top."""
    name: str
    x: float
    y: float
    angle: float
    size: tuple
    top: float          # Z of the robot
    side_gap: float     # a part that is lower than `top` must stay this far away from the sides


@dataclass(frozen=True)
class CarriedPart:
    size: tuple         # long, short side, height (mm)
    angle: float        # of the long side when the part is picked, deg, robot frame
    dx: float = 0.0     # part centre minus tool position when it is picked
    dy: float = 0.0
    j5: tuple = (90.0, 90.0)    # joint 5 at the pick and at the release


@dataclass(frozen=True)
class Sample:
    """One moment of the trajectory."""
    step: str
    x: float
    y: float
    z: float            # tool
    bottom: float       # lowest point: of the part while carrying, else of the tool
    carrying: bool


class PackPlanner(RoutePlanner):
    TOP_GAP_MM = 10.0           # everything passes this far above the parts and walls. The empty tool may leave
                                # a cell at the height of the rim: it goes straight up by this gap first
    TOOL_MM = (40.0, 40.0)      # assumed size of the suction tool
    SAMPLE_MM, SAMPLE_DEG = 5.0, 1.0
    LEAVE = 4                   # P4: last saved point before the box

    def cell_route(self, points, place, lift, part: CarriedPart, blocks, wall_mm, box_step=None, name="Ô"):
        """(steps, samples). ValueError (Vietnamese) if the cell cannot be reached or something would be touched.

        place: tool pose at the release; wall_mm: height of the box; blocks: what stands in the box, and its walls.
        """
        if len(points) < self.PLACE:
            raise ValueError(f"Cần đủ các điểm P1 đến P{self.PLACE} trong danh sách.")
        height = part.size[2]
        # The released part stands on the floor of the box, at the same level as the others.
        up = self.above(place, max(height, wall_mm) + self.TOP_GAP_MM)
        free = self.above(place, max(0.0, wall_mm - height) + self.TOP_GAP_MM)
        leave = points[self.LEAVE - 1]
        route = RouteBuilder(self)
        route.pick(points, lift, box_step, part.j5[0])
        route.go(f"P{self.LEAVE}", leave)
        route.turn(part.j5[1])      # high above everything, before the part comes near the box
        if not self.line_move(route.joints, up, self.line_mm_s):
            raise ValueError(f"Robot không tới được Z={up[2]:.0f} mm phía trên ô (X={up[0]:.0f} Y={up[1]:.0f}), "
                             "cần độ cao này để không chạm vật đã xếp. Dời hộp lại gần robot hơn.")
        route.go(f"{name}↑", up)
        route.go(name, place, slow=True)
        route.valve(False)
        route.go(f"{name} nhấc", free, slow=True)
        route.go(f"P{self.LEAVE}", leave)
        route.home()
        samples = self.check(route.steps, part, blocks)
        return route.steps, samples

    # ---------- collision check ----------
    def moves(self, steps):
        """(step, joint positions on the way) for every step that moves the arm."""
        joints = self.arm.HOME_JOINTS
        for step in steps:
            if step.kind == "line":
                start = self.arm.fk(joints)
                n = max(1, math.ceil(math.dist(start[:3], step.pose[:3]) / self.SAMPLE_MM))
                way = [joints]
                for k in range(1, n + 1):
                    way.append(self.arm.ik([a + (b - a) * k / n for a, b in zip(start, step.pose)], way[-1]))
            elif step.kind in ("joint", "home"):
                end = self.arm.HOME_JOINTS if step.kind == "home" else self.arm.ik(step.pose, joints)
                turn = self.arm.max_turn(end, joints)       # every joint turns at the same speed and stops on its own
                n = max(1, math.ceil(turn / self.SAMPLE_DEG))
                way = [tuple(a + math.copysign(min(abs(b - a), turn * k / n), b - a) for a, b in zip(joints, end))
                       for k in range(n + 1)]
            else:
                yield step, []
                continue
            joints = way[-1]
            yield step, way

    def check(self, steps, part: CarriedPart, blocks):
        """Samples of the whole trajectory. ValueError when the part or the tool comes too close to a block."""
        out, carrying, j1_pick, joints = [], False, 0.0, self.arm.HOME_JOINTS
        j5 = j5_pick = self.arm.J5_HOME
        for step, way in self.moves(steps):
            if step.kind == "valve":
                carrying = step.open_
                if carrying:
                    j1_pick, j5_pick = joints[0], j5
            elif step.kind == "turn":
                j5 = step.j5
            for joints in way:
                x, y, z, _ = self.arm.fk(joints)
                bottom = z - part.size[2] if carrying else z
                out.append(Sample(step.name, x, y, z, bottom, carrying))
                above = self.TOP_GAP_MM if carrying else 0.0
                low = [b for b in blocks if bottom < b.top + above - 0.1]
                if not low:
                    continue
                if carrying:    # joint 1 turns the part together with the arm, joint 5 on its own
                    turn = math.radians(joints[0] - j1_pick + self.arm.J5_TURN * (j5 - j5_pick))
                    cs, sn = math.cos(turn), math.sin(turn)
                    thing = self.outline(x + cs * part.dx - sn * part.dy, y + sn * part.dx + cs * part.dy,
                                         part.angle + math.degrees(turn), part.size)
                else:
                    thing = self.outline(x, y, joints[0], self.TOOL_MM)
                for b in low:
                    gap = self.gap(thing, self.outline(b.x, b.y, b.angle, b.size))
                    if gap < b.side_gap:
                        raise ValueError(f"{'Vật đang mang' if carrying else 'Đầu hút'} chỉ cách {b.name} {max(gap, 0):.0f} mm "
                                         f"ở bước {step.name} (Z={z:.0f}).")
        return out

    @staticmethod
    def outline(x, y, angle, size):
        a = math.radians(angle)
        ux, uy, h, w = math.cos(a), math.sin(a), size[0] / 2, size[1] / 2
        return [(x + ux * i * h - uy * j * w, y + uy * i * h + ux * j * w) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

    @staticmethod
    def gap(p, q):
        """Distance between two rectangles (never more than the real one); negative = they overlap."""
        best = -math.inf
        for r in (p, q):
            for (ax, ay), (bx, by) in ((r[0], r[1]), (r[1], r[2])):
                length = math.hypot(bx - ax, by - ay)
                nx, ny = (bx - ax) / length, (by - ay) / length
                a, b = [x * nx + y * ny for x, y in p], [x * nx + y * ny for x, y in q]
                best = max(best, min(b) - max(a), min(a) - max(b))
        return best
