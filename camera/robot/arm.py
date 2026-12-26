"""Kinematics and limits of the 5-axis arm. Copies of src/main.cpp: keep them in sync."""
import math


class RobotArm:
    # Geometry (mm), firmware namespace kin
    D0, A1, D1, D2, LA, L, E = 201.3, 37.5, 160.0, 137.918, 40.278, 67.933 + 81.0, 0.205
    PHI = math.degrees(math.atan2(15.0, 137.1))
    MIN_DEG, MAX_DEG = (-150.0, -90.0, -145.0, -150.0), (150.0, 13.0, -42.0, 150.0)  # firmware DEF_MIN/MAX_DEG
    J1_SIGN = -1  # firmware DEF_SIGN of ID1. Files saved with the old +1 have no "j1_sign" entry and Y mirrored
    HOME_JOINTS = (0.0, 0.0, -90.0, 0.0)  # GOTO ALL 0 0 -90 0
    # Joint 5 (servo) turns the tool about its own axis, which is vertical while BETA = 0. It moves neither X, Y nor
    # Z, so it is kept apart from joints 1-4:  direction of the part = J1 + J5_TURN * (J5 - J5_HOME) + constant
    J5_HOME, J5_MIN, J5_MAX = 90.0, 45.0, 135.0     # deg, limits as in src/servo_j5.h
    J5_TURN = 1.0           # part turns this many deg (+ = counter-clockwise from above) per deg of the servo
    J5_DEG_S, J5_SETTLE_S = 45.0, 0.3               # src/servo_j5.h

    def __init__(self):
        self.home_pose = self.fk(self.HOME_JOINTS)
        self.tool = (0.0, 0.0)  # suction cup from the calculated tool position, mm: (away from the base, to its left)
        self.use_j5 = True      # False: joint 5 gets no commands, the tool is fixed at its middle

    @staticmethod
    def wrap180(a):
        return (a + 180.0) % 360.0 - 180.0

    @staticmethod
    def max_turn(a, b):
        return max(abs(x - y) for x, y in zip(a, b))

    def cup_offset(self, j1):
        """Suction cup minus calculated tool position in robot X, Y, with joint 1 at j1 deg. It turns with the arm."""
        f, s = self.tool
        c, n = math.cos(math.radians(j1)), math.sin(math.radians(j1))
        return c * f - n * s, n * f + c * s

    def pose_for_cup(self, pose):
        """Tool pose that puts the suction cup at X, Y of `pose`."""
        x, y = pose[:2]
        for _ in range(4):      # joint 1 changes a little with the correction
            j = self.ik((x, y, *pose[2:]), self.HOME_JOINTS)
            if j is None:
                raise ValueError("Vật ngoài tầm với của robot.")
            dx, dy = self.cup_offset(j[0])
            x, y = pose[0] - dx, pose[1] - dy
        return (round(x, 2), round(y, 2), *pose[2:])

    def j5_angles(self, turn, pick=None):
        """(J5 at the pick, J5 at the release) that turn a part by `turn` deg about the vertical, + = CCW from above.
        The pick stays at the middle unless the turn needs more. pick: the part already hangs on the tool."""
        if not self.use_j5:
            return self.J5_HOME, self.J5_HOME
        d = turn / self.J5_TURN
        lo, hi = self.J5_MIN, self.J5_MAX
        if pick is None:
            pick = min(max(self.J5_HOME, lo - d), hi - d)
        place = pick + d
        if not (lo - 0.05 <= pick <= hi + 0.05 and lo - 3 <= place <= hi + 3):
            raise ValueError(f"Khớp 5 không xoay được vật {turn:.0f}°.")
        return round(min(max(pick, lo), hi), 1), round(min(max(place, lo), hi), 1)

    def fk(self, c):
        """Joint angles -> X, Y, Z (mm), BETA (deg)."""
        a1, t2, t3, t4 = math.radians(c[0]), c[1] + 90.0, c[2] + self.PHI, c[3] - self.PHI
        a2, a23, b = math.radians(t2), math.radians(t2 + t3), math.radians(t2 + t3 + t4)
        r = self.A1 + self.D1 * math.cos(a2) + self.D2 * math.cos(a23) + self.LA * math.cos(b) + self.L * math.sin(b)
        return (math.cos(a1) * r + self.E * math.sin(a1), math.sin(a1) * r - self.E * math.cos(a1),
                self.D0 + self.D1 * math.sin(a2) + self.D2 * math.sin(a23) + self.LA * math.sin(b)
                - self.L * math.cos(b), t2 + t3 + t4)

    def ik(self, pose, near):
        """Joint angles inside RANGE closest to `near` (same choice as the firmware), or None."""
        x, y, z, beta = pose
        if x * x + y * y <= self.E * self.E + 1e-9:
            return None
        q, b = math.sqrt(x * x + y * y - self.E * self.E), math.radians(beta)
        best, best_cost = None, math.inf
        for root in (q, -q):
            t1 = math.atan2(y, x) - math.atan2(-self.E, root)
            c = x * math.cos(t1) + y * math.sin(t1) - self.A1 - self.LA * math.cos(b) - self.L * math.sin(b)
            ez = z - self.D0 - self.LA * math.sin(b) + self.L * math.cos(b)
            det = c * c + ez * ez
            c3 = (det - self.D1 * self.D1 - self.D2 * self.D2) / (2 * self.D1 * self.D2)
            if det < 1e-9 or abs(c3) > 1.0:
                continue
            for sign in (1.0, -1.0):
                s3 = sign * math.sqrt(1.0 - c3 * c3)
                t2 = math.degrees(math.atan2((ez * (self.D1 + self.D2 * c3) - c * self.D2 * s3) / det,
                                             (c * (self.D1 + self.D2 * c3) + ez * self.D2 * s3) / det))
                t3 = math.degrees(math.atan2(s3, c3))
                sol = tuple(self.wrap180(v) for v in (math.degrees(t1), t2 - 90.0, t3 - self.PHI, beta - t2 - t3 + self.PHI))
                if any(not lo <= v <= hi for v, lo, hi in zip(sol, self.MIN_DEG, self.MAX_DEG)):
                    continue
                if math.dist(self.fk(sol)[:3], (x, y, z)) > 0.5:
                    continue
                cost = sum(abs(a - n) for a, n in zip(sol, near))
                if cost < best_cost:
                    best, best_cost = sol, cost
        return best

    def mirror_y(self, x, y):
        """X, Y of the same physical pose after the sign of joint 1 was changed (theta1 -> -theta1)."""
        q = math.sqrt(max(x * x + y * y - self.E * self.E, 0.0))
        t = -(math.atan2(y, x) - math.atan2(-self.E, q))
        return math.cos(t) * q + self.E * math.sin(t), math.sin(t) * q - self.E * math.cos(t)
