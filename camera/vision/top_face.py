"""Outlines the top face of the parts on a belt picture from their white dots, without the neural network.
Used to label training pictures, so the network can also learn from parts it does not find yet."""
import cv2
import numpy as np


class TopFace:
    LONG, SHORT = 61.0, 41.0    # px, the 60 x 40 mm face at the height of the part top (0.98 mm/px)
    DOT_AREA = (12, 150)        # px
    DOT_LIGHT = 60              # the dot is this much brighter than the face around it
    FACE_VALUE, FACE_COLOUR = 150, 80   # the face is dark and grey: HSV value and saturation below this
    SAME, OTHER = 6.0, 18.0     # Lab distance to the face colour: up to SAME = face, from OTHER = something else
    MIN_EDGE = 0.25             # likeness must drop this much across the weakest edge, less = outline not certain
    MIN_INSIDE = 0.85           # mean likeness inside the outline
    BELT = (26, 94)             # columns of the belt between the rails
    OTHER_AREA = 900            # px, dark grey area that belongs to no labelled part (robot, part without a dot)
    REACH = 34                  # px, side faces and shadow end this far from the top face

    def __init__(self, image):
        """image: BGR picture of the belt."""
        self.hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        self.lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), (3, 3), 0).astype(np.float32)

    def dots(self):
        """[(u, v)] of all white dots on a dark grey face."""
        colour, value = self.hsv[:, :, 1], self.hsv[:, :, 2].astype(np.float32)
        around = cv2.medianBlur(self.hsv[:, :, 2], 21).astype(np.float32)
        count, label, stats, centre = cv2.connectedComponentsWithStats((value > around + self.DOT_LIGHT).astype(np.uint8))
        rows, cols = np.ogrid[:value.shape[0], :value.shape[1]]
        found = []
        for i in range(1, count):
            w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
            if not self.DOT_AREA[0] <= area <= self.DOT_AREA[1] or max(w, h) > 1.6 * min(w, h) or area < 0.5 * w * h:
                continue
            dist, radius = np.hypot(rows - centre[i][1], cols - centre[i][0]), max(w, h) / 2
            if not self.BELT[0] <= centre[i][0] <= self.BELT[1]:
                continue
            ring = (dist > radius + 1.5) & (dist < radius + 6)
            if (np.percentile(value[ring], 90) < self.FACE_VALUE and np.percentile(colour[ring], 90) < self.FACE_COLOUR
                    and np.ptp(np.percentile(value[ring], (5, 95))) < 45):
                found.append((float(centre[i][0]), float(centre[i][1])))
        return found

    def likeness(self, dot):
        """1 = colour of the face around the dot, 0 = side face, belt or glare. The dot itself counts as face."""
        rows, cols = np.ogrid[:self.lab.shape[0], :self.lab.shape[1]]
        dist = np.hypot(rows - dot[1], cols - dot[0])
        face = np.median(self.lab[(dist > 7) & (dist < 15)], axis=0)
        diff = self.lab - face
        diff[:, :, 0] = np.where(diff[:, :, 0] > 0, diff[:, :, 0] / 4, diff[:, :, 0])  # glare spreads into the edge pixels
        same = np.clip((self.OTHER - np.linalg.norm(diff, axis=2)) / (self.OTHER - self.SAME), 0, 1)
        same[dist < 8] = 1
        return same

    @staticmethod
    def compare(same, u, v, angle, long, short):
        """Arguments: arrays of length n. Returns the drop of likeness across the 4 edges (n x 4) and the
        mean likeness inside (n)."""
        c, s = np.cos(np.radians(angle))[:, None], np.sin(np.radians(angle))[:, None]
        h, w = same.shape

        def at(x, y):  # x along the long side, y along the short side, n x points
            col = np.clip(np.round(u[:, None] + c * x - s * y).astype(int), 0, w - 1)
            row = np.clip(np.round(v[:, None] + s * x + c * y).astype(int), 0, h - 1)
            return same[row, col]

        line = np.linspace(-0.45, 0.45, 17)
        p, q = long[:, None] * line, short[:, None] * line
        drop = []
        for sign in (1, -1):
            for half, along, turned in ((long, q, False), (short, p, True)):
                values = []
                for step in (-2, 2):  # just inside, just outside
                    edge = np.broadcast_to(sign * (half[:, None] / 2 + step), along.shape)
                    values.append((at(along, edge) if turned else at(edge, along)).mean(1))
                drop.append(values[0] - values[1])
        gx, gy = (g.ravel() for g in np.meshgrid(np.linspace(-0.49, 0.49, 15), np.linspace(-0.49, 0.49, 11)))
        return np.stack(drop, 1), at(long[:, None] * gx, short[:, None] * gy).mean(1)

    @classmethod
    def around(cls, frame, dot, hidden=0):
        """fit() on the full camera picture."""
        half = 60
        x, y = max(int(dot[0]) - half, 0), max(int(dot[1]) - half, 0)
        face = cls(frame[y:y + 2 * half, x:x + 2 * half]).fit((dot[0] - x, dot[1] - y), hidden)
        return face and ((face[0][0] + x, face[0][1] + y), *face[1:])

    def fit(self, dot, hidden=0):
        """((u, v), (long, short), angle) of the face around the dot, or None when it is not clearly visible.
        hidden: this many edges may be invisible (in the box: table and part have the same colour)."""
        same = self.likeness(dot)
        best = np.array([dot[0], dot[1], 0.0, self.LONG, self.SHORT])
        size = np.array([-3, 0, 3.0])
        for steps in ((np.arange(-3, 3.1, 3), np.arange(-3, 3.1, 3), np.arange(0, 180, 3.0), size, size),
                      (np.arange(-2, 2.1, 1), np.arange(-2, 2.1, 1), np.arange(-3, 3.1, 1.5), size / 2, size / 2),
                      (np.arange(-1, 1.1, 0.5), np.arange(-1, 1.1, 0.5), np.arange(-1, 1.1, 0.5), size / 4, size / 4)):
            grid = best + np.stack([g.ravel() for g in np.meshgrid(*steps, indexing="ij")], 1)
            drop, inside = self.compare(same, *grid.T)
            area = grid[:, 3] * grid[:, 4] / (self.LONG * self.SHORT)
            best = grid[np.argmax(drop.mean(1) + 6 * (inside - 0.5) * area)]  # covers all of the face, nothing else
        drop, inside = self.compare(same, *best[:, None])
        if np.sort(drop[0])[hidden] < self.MIN_EDGE or inside[0] < self.MIN_INSIDE:
            return None
        return (best[0], best[1]), (best[3], best[4]), best[2] % 180

    def label(self):
        """(mask, faces, problem). mask: 0 background, 1 part, 2 its border, as in the AI_ROBOT training data.
        problem: "" or the reason why this picture cannot be labelled."""
        mask = np.zeros(self.lab.shape[:2], np.uint8)
        dots = self.dots()
        if not dots:
            return mask, [], "không thấy chấm trắng nào trên băng tải"
        faces, near = [], np.zeros_like(mask)
        for dot in dots:
            face = self.fit(dot)
            if face is None:
                return mask, faces, "không thấy rõ 4 cạnh mặt trên của vật (bị che hoặc quá tối)"
            faces.append(face)
            corners = np.int32(np.round(cv2.boxPoints((face[0], face[1], face[2]))))
            one = cv2.fillConvexPoly(np.zeros_like(mask), corners, 1)
            if one[0].any() or one[-1].any() or one[:, 0].any() or one[:, -1].any():
                return mask, faces, "vật nằm sát mép ảnh"
            inner = cv2.erode(one, np.ones((5, 5), np.uint8))
            mask[one > 0] = 2
            mask[inner > 0] = 1
            near |= cv2.dilate(one, np.ones((2 * self.REACH + 1,) * 2, np.uint8))
        dark = ((self.hsv[:, :, 2] < 110) & (self.hsv[:, :, 1] < 70) & (near == 0)).astype(np.uint8)
        dark[:, :26] = dark[:, 94:] = 0  # rails and the table beside them
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(dark)
        if count > 1 and stats[1:, cv2.CC_STAT_AREA].max() > self.OTHER_AREA:
            return mask, faces, "có tay robot, hoặc vật không thấy chấm, trên băng tải"
        return mask, faces, ""
