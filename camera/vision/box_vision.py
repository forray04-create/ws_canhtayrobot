"""Finds the white box (the tray for the parts) on the black table. No training: white, not coloured, and
its outline must be a rectangle of a plausible size. Display only, nothing here moves the robot.

The arm often covers a piece of the outline, so the rectangle is fitted to the visible white area and
then checked: at least three sides must really be white along most of their length.
"""
from dataclasses import dataclass

import cv2
import numpy as np

AREA = (570, 60, 905, 635)      # x0, y0, x1, y1 on the 1280x720 frame: black table right of the belt
COLOUR_MAX = 50                 # HSV saturation; the box has about 9-17
WHITE_LEVEL = 0.45              # white limit between table brightness (0) and box brightness (1), follows the light
CONTRAST_MIN = 70               # box minus table brightness (about 175 in the lab light)
EDGE_FILL = 0.2                 # an edge row must be white along this share, drops screws touching the outline
SHORT_PX, LONG_PX = (88, 120), (118, 160)  # accepted sides; the real box (120 x 160 mm) is 102 x 139 px
SIDE_WHITE = 0.6                # a side counts as seen when this share of it is white
SIDES_MIN = 3
SMOOTH = 7                      # detections averaged (median)
MOVED_PX = 12                   # farther than this from the average = the box was moved, start again
CLEAR = 0.9                     # outline seen at least this well: remembered for later
STILL_SIDE = 0.4                # share of a remembered side that must still be white inside and dark outside
LOST_AFTER = 5                  # missed this many times in a row = no box


@dataclass
class Box:
    corners: np.ndarray         # 4 x 2 pixels, in order around the box
    seen: float                 # share of the outline that is visible, 0..1
    fresh: bool = True          # seen on the newest picture, not only remembered

    @property
    def centre(self):
        return self.corners.mean(axis=0)


class BoxFinder:
    @staticmethod
    def _side_support(white, corners):
        """Share of white pixels just inside each of the four sides."""
        centre, out = corners.mean(axis=0), []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            inward = centre - (a + b) / 2
            inward /= np.linalg.norm(inward)
            pts = a + (b - a) * np.linspace(0.04, 0.96, 60)[:, None]
            hit = np.zeros(60, bool)
            for d in (2, 4, 6):     # the rim may look slightly curved or shaded
                p = np.int32(np.round(pts + inward * d))
                p[:, 0] = p[:, 0].clip(0, white.shape[1] - 1)
                p[:, 1] = p[:, 1].clip(0, white.shape[0] - 1)
                hit |= white[p[:, 1], p[:, 0]] > 0
            out.append(float(hit.mean()))
        return out

    @staticmethod
    def _trim(points, rect):
        """Rectangle around `points` without thin bits sticking out of the outline."""
        axes = cv2.boxPoints(rect)
        u, v = axes[1] - axes[0], axes[2] - axes[1]
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        limits = []
        for axis, across in ((u, lv), (v, lu)):
            pos = np.floor((points - axes[0]) @ axis).astype(int)
            lowest = pos.min()
            rows = np.nonzero(np.bincount(pos - lowest) >= EDGE_FILL * across)[0]
            if not len(rows):
                return axes
            limits.append((rows[0] + lowest, rows[-1] + lowest + 1))
        (u0, u1), (v0, v1) = limits
        return np.float32([axes[0] + u * a + v * b for a, b in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))])

    def _white(self, frame):
        """Mask of the white pixels in AREA, or None when nothing is much brighter than the table."""
        x0, y0, x1, y1 = AREA
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        table, bright = np.percentile(hsv[::2, ::2, 2], (50, 97))
        if bright - table < CONTRAST_MIN:
            return None
        limit = table + WHITE_LEVEL * (bright - table)
        white = ((hsv[:, :, 2] >= limit) & (hsv[:, :, 1] <= COLOUR_MAX)).astype(np.uint8)
        return cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def still_there(self, frame, corners):
        """Is the box still at the remembered `corners`? Tall parts inside hide some of its sides, so one long and
        one short side are enough; each must be white just inside and dark just outside."""
        white = self._white(frame)
        if white is None:
            return False
        corners = corners - AREA[:2]
        centre, good = corners.mean(axis=0), []
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            inward = centre - (a + b) / 2
            inward /= np.linalg.norm(inward)
            pts = a + (b - a) * np.linspace(0.04, 0.96, 60)[:, None]

            def hit(d):
                p = np.int32(np.round(pts + inward * d))
                return white[p[:, 1].clip(0, white.shape[0] - 1), p[:, 0].clip(0, white.shape[1] - 1)] > 0
            good.append(((hit(3) | hit(5)) & ~hit(-5)).mean() >= STILL_SIDE)
        return bool((good[0] or good[2]) and (good[1] or good[3]))

    def find(self, frame):
        """Full BGR camera frame -> Box or None."""
        white = self._white(frame)
        if white is None:
            return None
        x0, y0 = AREA[:2]
        count, label, stats, _ = cv2.connectedComponentsWithStats(white)
        pieces = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 150]
        pieces.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])
        points = {i: np.column_stack(np.nonzero(label == i)[::-1]).astype(np.float32) for i in pieces[:6]}

        best = None
        for seed in pieces[:3]:
            chosen = points[seed]
            for other in [None] + [i for i in points if i != seed]:  # the arm can cut the box into pieces
                trial = chosen if other is None else np.vstack([chosen, points[other]])
                rect = cv2.minAreaRect(trial)
                if min(rect[1]) < SHORT_PX[0]:
                    continue
                corners = self._trim(trial, rect)
                short, long_ = sorted((np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[1])))
                if not (SHORT_PX[0] <= short <= SHORT_PX[1] and LONG_PX[0] <= long_ <= LONG_PX[1]):
                    continue
                sides = self._side_support(white, corners)
                if sum(s >= SIDE_WHITE for s in sides) < SIDES_MIN:
                    continue
                score = float(np.mean(sides))
                if best is None or score > best[0] + 0.02:
                    best, chosen = (score, corners), trial
        if best is None:
            return None
        return Box(best[1] + (x0, y0), best[0])


class BoxTracker:
    """The box stands still: averages the detections and bridges short interruptions by the arm."""

    def __init__(self):
        self.finder = BoxFinder()
        self.history, self.missed = [], 0
        self.known = None           # outline when it was seen clearly last

    def update(self, frame):
        box = self.finder.find(frame)
        if self.known is not None and (box is None or box.seen < CLEAR) and self.finder.still_there(frame, self.known):
            box = Box(self.known.copy(), CLEAR)
        if box is None:
            self.missed += 1
            if self.missed >= LOST_AFTER:
                self.history = []
        else:
            self.missed = 0
            if self.history:    # same corner order as before
                ref = np.median([b.corners for b in self.history], axis=0)
                turns = [np.roll(box.corners, k, axis=0) for k in range(4)]
                box.corners = min(turns, key=lambda c: np.abs(c - ref).sum())
                if np.linalg.norm(box.corners - ref, axis=1).max() > MOVED_PX:
                    self.history = []
            self.history = (self.history + [box])[-SMOOTH:]
        if len(self.history) < 3:
            return None
        out = Box(np.median([b.corners for b in self.history], axis=0),
                  float(np.median([b.seen for b in self.history])), self.missed == 0)
        if out.fresh and out.seen >= CLEAR:
            self.known = out.corners
        return out
