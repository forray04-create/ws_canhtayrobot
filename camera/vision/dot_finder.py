"""Finds the white dot that is painted on the centre of every part."""
import cv2
import numpy as np


class DotFinder:
    # The centre of a part is the white dot painted on its top face, not the centre of the outline: the camera
    # also sees the side faces of a tall part, which moved the outline centre by 6 to 18 mm.
    AREA = (12, 150)    # px; the dots are 6 px wide (27-32 px in total)
    CONTRAST = 60       # brightness above the face around it (dots about 240, faces 90-120)
    RING_SPREAD = 45    # the face around the dot is even (real 9-12), glare and edges are not
    RING_COLOUR = 70    # HSV saturation around the dot (real up to 32), keeps the green belt out

    def find(self, frame, corners):
        """Pixel (u, v) of the one white dot inside the outline, or None when there is none or more than one."""
        x0, y0 = np.maximum(np.floor(corners.min(axis=0)).astype(int), 0)
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 1
        hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        colour, value = hsv[:, :, 1], hsv[:, :, 2].astype(np.float32)
        inside = np.zeros(value.shape, np.uint8)
        cv2.fillConvexPoly(inside, np.int32(np.round(corners - (x0, y0))), 1)
        if not inside.any():
            return None
        face = float(np.median(value[inside > 0]))
        count, label, stats, centre = cv2.connectedComponentsWithStats((value > face + self.CONTRAST).astype(np.uint8))
        rows, cols = np.ogrid[:value.shape[0], :value.shape[1]]
        found = []
        for i in range(1, count):
            w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
            u, v = centre[i]
            if not self.AREA[0] <= area <= self.AREA[1] or max(w, h) > 1.6 * min(w, h) or area < 0.5 * w * h:
                continue
            if not inside[int(round(v)), int(round(u))]:
                continue
            dist, radius = np.hypot(rows - v, cols - u), max(w, h) / 2
            ring = (dist > radius + 1.5) & (dist < radius + 4.5)
            low, high = np.percentile(value[ring], (5, 95))
            if (high - low > self.RING_SPREAD or high > value[label == i].max() - self.CONTRAST
                    or np.percentile(colour[ring], 90) > self.RING_COLOUR):
                continue
            near = dist <= radius + 1.5  # brightness-weighted centre, finer than one pixel
            weight = np.where(near, np.clip(value - np.median(value[ring]), 0, None), 0)
            found.append((float((weight * cols).sum() / weight.sum()) + x0, float((weight * rows).sum() / weight.sum()) + y0))
        return found[0] if len(found) == 1 else None
