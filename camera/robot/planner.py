"""Extra points and routes calculated from the saved points P1..P6.

Two kinds of moves:
  joint = GOTOXYZ. Each joint turns at the same deg/s and stops on its own, so the tool swings along
          an arc. Good for turning the base, bad close to a part.
  line  = PATH RUN. The tool follows a straight line, but the line must stay reachable: it cannot
          pass close to the base.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    kind: str              # "check" (must be at pose) | "line" | "joint" | "home" | "valve" | "box" (camera) | "turn" (J5)
    name: str
    pose: tuple = ()       # X, Y, Z, BETA
    slow: bool = False     # close to the part: use the approach speed
    open_: bool = False    # valve
    seconds: float = 0.0   # estimate without acceleration
    j5: float = 0.0        # "turn": angle of joint 5


class RoutePlanner:
    """Plans with one set of speeds. The path rules are copies of src/main.cpp: keep them in sync."""
    PATH_MAX_JUMP_DEG = 15.0
    MAX_WP = 10
    PICK, PLACE = 2, 6         # point numbers: suction on at P2, release at P6
    ARC_TURN_DEG = 30.0        # the base turns more than this -> go around, not straight
    ARC_SAG_MM = 15.0          # a straight piece between two arc points may cut in this much
    JOINT_SAG_MM = 10.0        # a joint move may dip this far below its lower end
    MIN_LIFT_MM = 10.0

    def __init__(self, arm, step_mm=5.0, line_mm_s=20.0, slow_mm_s=10.0, deg_s=5.0):
        self.arm = arm
        self.step_mm, self.line_mm_s, self.slow_mm_s, self.deg_s = step_mm, line_mm_s, slow_mm_s, deg_s

    def line_move(self, joints, pose, mm_s):
        """Straight line as firmware pathPlan() + pathTiming(). (joints at the end, seconds) or None."""
        start = self.arm.fk(joints)
        length = math.dist(start[:3], pose[:3])
        n = max(1, math.ceil(length / self.step_mm), math.ceil(abs(pose[3] - start[3]) / 2.0))
        seconds = 0.0
        for k in range(1, n + 1):
            nxt = self.arm.ik([a + (b - a) * k / n for a, b in zip(start, pose)], joints)
            if nxt is None or self.arm.max_turn(nxt, joints) > self.PATH_MAX_JUMP_DEG:
                return None
            seconds += max(length / n / mm_s, self.arm.max_turn(nxt, joints) / self.deg_s, 0.05)
            joints = nxt
        return joints, seconds

    def joint_move(self, joints, pose):
        """GOTOXYZ: (joints at the end, seconds, lowest Z on the way) or None."""
        end = self.arm.ik(pose, joints)
        if end is None:
            return None
        turn = self.arm.max_turn(end, joints)
        low = math.inf
        for k in range(101):
            done = turn * k / 100
            low = min(low, self.arm.fk([a + math.copysign(min(abs(b - a), done), b - a) for a, b in zip(joints, end)])[2])
        return end, turn / self.deg_s, low

    def turns_base(self, joints, pose):
        end = self.arm.ik(pose, joints)
        return end is not None and abs(end[0] - joints[0]) > self.ARC_TURN_DEG

    @staticmethod
    def above(p, dz):
        return p[0], p[1], p[2] + dz, p[3]

    def auto_route(self, points, lift, box_step=None):
        """Complete pick & place cycle from the saved points. ValueError (Vietnamese) if it is impossible.

        box_step: name of the steps that look at the box, before the robot leaves HOME and again before the
        part is carried to the place side (the arm is still over the belt, so it does not hide the box).
        """
        if len(points) < self.PLACE:
            raise ValueError(f"Cần đủ các điểm P1 đến P{self.PLACE} trong danh sách.")
        route = RouteBuilder(self)
        between = route.pick(points, lift, box_step)
        for n in between[1:]:
            route.go(f"P{n}", points[n - 1])
        name, place = f"P{self.PLACE}", points[self.PLACE - 1]
        up = route.approach(name, place, lift)
        route.go(f"{name}↑", up)
        route.go(name, place, slow=True)
        route.valve(False)
        route.go(f"{name}↑", up, slow=True)
        for n in reversed(between[1:]):  # back the same way; P3 belongs to the pick side
            route.go(f"P{n}", points[n - 1])
        route.home()
        return route.steps

    @staticmethod
    def release_pose(steps):
        """Where the tool stands when it lets the part go."""
        return next(a.pose for a, b in zip(steps, steps[1:]) if b.kind == "valve" and not b.open_)

    def path_points(self, points):
        """START path HOME -> P1 -> ... -> Pn as [(name, pose)], with arc points where the base turns.

        ValueError if a point is unreachable or the firmware limit of MAX_WP points is exceeded.
        """
        out, joints, last = [], self.arm.HOME_JOINTS, "HOME"
        for i, pose in enumerate(points, 1):
            name, start = f"P{i}", self.arm.fk(joints)
            end = self.arm.ik(pose, joints)
            if end is None:
                raise ValueError(f"{name} ngoài tầm với của robot.")
            for extra in range(0, self.MAX_WP):
                if extra == 0 and self.turns_base(joints, pose):
                    continue
                r0, r1 = math.hypot(*start[:2]), math.hypot(*pose[:2])
                a0 = math.atan2(start[1], start[0])
                turn = math.radians(end[0] - joints[0])
                if extra and max(r0, r1) * (1 - math.cos(turn / (extra + 1) / 2)) > self.ARC_SAG_MM:
                    continue
                piece, j = [], joints
                for k in range(1, extra + 2):
                    s = k / (extra + 1)
                    if k <= extra:
                        r, a = r0 + (r1 - r0) * s, a0 + turn * s
                        q = (r * math.cos(a), r * math.sin(a), start[2] + (pose[2] - start[2]) * s,
                             start[3] + (pose[3] - start[3]) * s)
                        piece.append((f"{last}~{name}" + (f".{k}" if extra > 1 else ""), q))
                    else:
                        q = pose
                        piece.append((name, q))
                    move = self.line_move(j, q, self.line_mm_s)
                    if move is None:
                        break
                    j = move[0]
                else:
                    out += piece
                    joints, last = j, name
                    break
            else:
                raise ValueError(f"Không tìm được đường đi {last} → {name}.")
        if len(out) > self.MAX_WP:
            raise ValueError(f"Quỹ đạo cần {len(out)} điểm (kể cả điểm vòng), firmware chỉ nhận {self.MAX_WP}. Hãy bớt điểm.")
        return out


class RouteBuilder:
    """Adds one step after the other and remembers where the arm is. ValueError when a step is impossible."""

    def __init__(self, planner: RoutePlanner):
        self.plan, self.arm = planner, planner.arm
        self.joints, self.last = self.arm.HOME_JOINTS, "HOME"
        self.j5 = self.arm.J5_HOME
        self.steps = [Step("check", "HOME", self.arm.home_pose)]

    def go(self, name, pose, slow=False):
        plan, straight = self.plan, None
        if slow or not plan.turns_base(self.joints, pose):
            straight = plan.line_move(self.joints, pose, plan.slow_mm_s if slow else plan.line_mm_s)
        if straight:
            self.joints, seconds = straight
            self.steps.append(Step("line", name, pose, slow, seconds=seconds))
        else:
            if slow:
                raise ValueError(f"Không đi thẳng được đoạn {self.last} → {name}.")
            z0, move = self.arm.fk(self.joints)[2], plan.joint_move(self.joints, pose)
            if move is None:
                raise ValueError(f"{name} ngoài tầm với của robot.")
            if move[2] < min(z0, pose[2]) - plan.JOINT_SAG_MM:
                raise ValueError(f"Đoạn {self.last} → {name} bị võng xuống Z={move[2]:.0f} mm. Hãy nâng cao hai điểm này.")
            self.joints = move[0]
            self.steps.append(Step("joint", name, pose, seconds=move[1]))
        self.last = name

    def approach(self, name, p, lift):
        """Point above p: as high as asked, lower if the arm cannot reach that high."""
        h = lift
        while h >= self.plan.MIN_LIFT_MM:
            up = self.plan.above(p, h)
            first = self.plan.line_move(self.joints, up, self.plan.line_mm_s)
            if first and self.plan.line_move(first[0], p, self.plan.slow_mm_s):
                return up
            h -= 5.0
        raise ValueError(f"Không có điểm tiếp cận phía trên {name} (từ {self.last}). Hãy dời {name} lại gần robot hơn.")

    def valve(self, open_: bool):
        self.steps.append(Step("valve", "HÚT" if open_ else "NHẢ", open_=open_))

    def turn(self, j5):
        if not self.arm.use_j5:
            return
        seconds = abs(j5 - self.j5) / self.arm.J5_DEG_S + self.arm.J5_SETTLE_S
        self.steps.append(Step("turn", f"XOAY J5 {j5:.0f}°", seconds=seconds, j5=j5))
        self.j5 = j5

    def pick(self, points, lift, box_step, j5=None):
        """HOME -> suction at P2 -> P3. Returns the numbers of the points between the pick and the place point."""
        plan = self.plan
        if box_step:
            self.steps.append(Step("box", box_step))
        self.turn(self.arm.J5_HOME if j5 is None else j5)
        name, p = f"P{plan.PICK}", points[plan.PICK - 1]
        up = self.approach(name, p, lift)
        self.go(f"{name}↑", up)
        self.go(name, p, slow=True)
        self.valve(True)
        self.go(f"{name}↑", up, slow=True)
        between = range(plan.PICK + 1, plan.PLACE)
        self.go(f"P{between[0]}", points[between[0] - 1])
        if box_step:
            self.steps.append(Step("box", box_step))
        return between

    def home(self):
        z0, move = self.arm.fk(self.joints)[2], self.plan.joint_move(self.joints, self.arm.home_pose)
        if move[2] < min(z0, self.arm.home_pose[2]) - self.plan.JOINT_SAG_MM:
            raise ValueError(f"Đoạn {self.last} → HOME bị võng xuống Z={move[2]:.0f} mm. Hãy nâng cao {self.last}.")
        self.steps.append(Step("home", "HOME", self.arm.home_pose, seconds=move[1]))
