"""Measures how regularly a repeated task runs."""
import threading
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Rate:
    hz: float        # runs per second
    work_ms: float   # mean time of one run
    gap_ms: float    # longest time between two runs
    age_s: float     # time since the last run


class RateMeter:
    """tick() is called by the thread that does the work, read() by the GUI."""
    WINDOW_S = 5.0

    def __init__(self):
        self.lock = threading.Lock()
        self.runs = deque()  # (time, work in s)

    def reset(self):
        with self.lock:
            self.runs.clear()

    def tick(self, work_s: float = 0.0):
        now = time.perf_counter()
        with self.lock:
            self.runs.append((now, work_s))
            while now - self.runs[0][0] > self.WINDOW_S:
                self.runs.popleft()

    def read(self):
        """Rate, or None before the first run."""
        with self.lock:
            runs = list(self.runs)
        if not runs:
            return None
        times = [t for t, _ in runs]
        span = times[-1] - times[0]
        return Rate(hz=(len(runs) - 1) / span if span > 0 else 0.0,
                    work_ms=1000 * sum(w for _, w in runs) / len(runs),
                    gap_ms=1000 * max((b - a for a, b in zip(times, times[1:])), default=0.0),
                    age_s=time.perf_counter() - times[-1])
