"""Draws the results on the live picture (cv2 text: ASCII only)."""
import cv2
import numpy as np


class Overlay:
    MAX_AGE_S = 0.5     # older results are not drawn

    @staticmethod
    def draw_parts(img, parts, belt_map=None):
        """Draws on a full camera frame. R = robot coordinates, B = belt coordinates."""
        for p in parts:
            colour = (0, 220, 0) if p.still else (0, 200, 255)  # green = standing still, yellow = moving, red = no dot
            if not p.dot:
                colour = (0, 0, 255)
            cv2.polylines(img, [np.int32(np.round(p.corners))], True, colour, 2)
            cy = p.corners[:, 1].mean()
            text = f"#{p.id} {p.kind or '?'} "
            if p.dot:
                cv2.drawMarker(img, tuple(int(round(v)) for v in p.dot), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
                x, y = belt_map.to_robot(p.x, p.y) if belt_map else (p.x, p.y)
                text += f"{'R' if belt_map else 'B'}({x:.0f},{y:.0f})"
            else:
                text += "KHONG THAY CHAM"
            at = (int(p.corners[:, 0].max()) + 8, int(cy) + 6)
            for col, thick in (((0, 0, 0), 4), (colour, 2)):
                cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, thick, cv2.LINE_AA)

    @staticmethod
    def draw_box(img, box, cells=(), title="HOP"):
        """cells: [(4 x 2 pixel outline, number, used)] from box_cells.layout()."""
        colour = (255, 0, 255)
        for poly, number, used in cells:
            poly = np.int32(np.round(poly))
            cv2.polylines(img, [poly], True, (0, 140, 0) if used else (200, 80, 0), 1, cv2.LINE_AA)
            x, y = poly.mean(axis=0).astype(int)
            cv2.putText(img, f"{number} X" if used else str(number), (int(x) - 7, int(y) + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 140, 0) if used else (200, 80, 0), 2, cv2.LINE_AA)
        cv2.polylines(img, [np.int32(np.round(box.corners))], True, colour, 2)
        cx, cy = (int(v) for v in box.centre)
        cv2.drawMarker(img, (cx, cy), colour, cv2.MARKER_CROSS, 16, 2)
        at = (int(box.corners[:, 0].min()), int(box.corners[:, 1].min()) - 8)
        for col, thick in (((0, 0, 0), 4), (colour, 2)):
            cv2.putText(img, title, at, cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, thick, cv2.LINE_AA)
