"""Picture of the planned trajectory: from above (as the camera sees it) and the height along the way."""
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygonF

from robot.pack_planner import PackPlanner

CARRY, EMPTY, PART, WALL, TARGET, TEXT = (QColor(c) for c in ("#2e7d32", "#1565c0", "#90a4ae", "#546e7a", "#bf5500", "#37474f"))
TITLE_PX, MARGIN_PX = 18, 6


class PlanView:
    @classmethod
    def draw(cls, label, samples, blocks, placement):
        """Fills a QLabel with both views."""
        ratio, w, h = label.devicePixelRatioF(), label.width(), label.height()
        pic = QPixmap(round(w * ratio), round(h * ratio))
        pic.setDevicePixelRatio(ratio)
        pic.fill(QColor("#fbfcfd"))
        p = QPainter(pic)
        p.setRenderHint(QPainter.Antialiasing)
        half = w * 0.42
        cls.top(p, QRectF(0, 0, half, h), samples, blocks, placement)
        cls.side(p, QRectF(half, 0, w - half, h), samples, blocks)
        p.end()
        label.setPixmap(pic)

    @staticmethod
    def title(p, area, text):
        p.setPen(TEXT)
        p.drawText(QRectF(area.x() + MARGIN_PX, area.y(), area.width(), TITLE_PX), Qt.AlignVCenter, text)

    @classmethod
    def top(cls, p, area, samples, blocks, placement):
        cls.title(p, area, "Nhìn từ trên")
        target = PackPlanner.outline(*placement.centre, placement.angle, placement.carried.size)
        shapes = [(PackPlanner.outline(b.x, b.y, b.angle, b.size), WALL if b.name == "thành hộp" else PART) for b in blocks]
        points = [(0.0, 0.0)] + [(s.x, s.y) for s in samples] + [q for shape, _ in shapes for q in shape]
        xs, ys = [-x for x, _ in points], [y for _, y in points]     # the camera sees +X on the left, +Y at the bottom
        scale = min((area.width() - 2 * MARGIN_PX) / (max(xs) - min(xs)),
                    (area.height() - TITLE_PX - 2 * MARGIN_PX) / (max(ys) - min(ys)))
        at = lambda x, y: QPointF(area.x() + MARGIN_PX + (-x - min(xs)) * scale, area.y() + TITLE_PX + MARGIN_PX + (y - min(ys)) * scale)
        p.setPen(Qt.NoPen)
        for shape, color in shapes + [(target, TARGET)]:
            p.setBrush(color)
            p.drawPolygon(QPolygonF([at(*q) for q in shape]))
        p.setBrush(TEXT)
        p.drawEllipse(at(0, 0), 4, 4)
        p.setPen(TEXT)
        p.drawText(at(0, 0) + QPointF(6, 10), "robot")
        cls.track(p, samples, lambda s, _: at(s.x, s.y))

    @classmethod
    def side(cls, p, area, samples, blocks):
        cls.title(p, area, "Độ cao: điểm thấp nhất (xanh lá = đang mang vật)")
        way = [0.0]
        for a, b in zip(samples, samples[1:]):
            way.append(way[-1] + math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)))
        top = max(s.bottom for s in samples)
        low = min(0.0, min(s.bottom for s in samples))
        left, right = area.x() + 34, area.right() - MARGIN_PX
        up, down = area.y() + TITLE_PX + MARGIN_PX, area.bottom() - MARGIN_PX
        at = lambda d, z: QPointF(left + (right - left) * d / way[-1], down - (down - up) * (z - low) / (top - low))
        limit = max((b.top for b in blocks), default=None)
        for z, color in ((0.0, WALL), (limit, TARGET), (top, WALL)):
            if z is not None:
                p.setPen(QPen(color, 1, Qt.DashLine))
                p.drawLine(at(0, z), at(way[-1], z))
                p.drawText(QRectF(area.x(), at(0, z).y() - 8, 30, 16), Qt.AlignRight | Qt.AlignVCenter, f"{z:.0f}")
        cls.track(p, samples, lambda s, i: at(way[i], s.bottom))

    @staticmethod
    def track(p, samples, at):
        for i, (a, b) in enumerate(zip(samples, samples[1:])):
            if a.carrying == b.carrying:
                p.setPen(QPen(CARRY if a.carrying else EMPTY, 2))
                p.drawLine(at(a, i), at(b, i + 1))
