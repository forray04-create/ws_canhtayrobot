"""One part seen on the belt."""
from dataclasses import dataclass

import numpy as np

STILL_MM_S = 10.0       # slower than this = standing still (the belt runs at about 76 mm/s)


@dataclass
class Part:
    id: int
    x: float            # white dot, belt frame, mm; nan = dot not found
    y: float
    angle: float        # long side against belt X, -90..90 deg
    length: float       # mm
    width: float
    kind: str           # box type A-F, "" = no known size fits
    confidence: float   # 0..1
    speed: float        # mm/s, nan until measured
    corners: np.ndarray  # outline, 4 x 2 pixels on the full camera frame
    dot: tuple = None    # pixel of the white dot, None = not found

    @property
    def text(self) -> str:
        return f"{self.x:.1f}, {self.y:.1f}" if self.dot else "không thấy chấm"

    @property
    def still(self) -> bool:
        return self.speed < STILL_MM_S  # nan -> False
