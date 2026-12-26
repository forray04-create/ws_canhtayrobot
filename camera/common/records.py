"""Files in logs/: everything shown in the log box, and one line per automatic cycle.

A full disk or a file that is open in Excel must never disturb the robot, so nothing here raises OSError."""
import csv
import time
from datetime import datetime
from pathlib import Path


class TextLog:
    """logs/log_<day>.txt"""

    def __init__(self, folder: Path):
        self.folder = folder
        self.file, self.day = None, ""

    def write(self, line: str):
        now = datetime.now()
        try:
            if self.file is None or self.day != f"{now:%Y-%m-%d}":
                self.close()
                self.folder.mkdir(exist_ok=True)
                self.day = f"{now:%Y-%m-%d}"
                self.file = open(self.folder / f"log_{self.day}.txt", "a", encoding="utf-8", buffering=1)
            self.file.write(f"[{now:%H:%M:%S}.{now.microsecond // 1000:03d}] {line}\n")
        except OSError:
            self.close()  # tried again with the next line

    def close(self):
        file, self.file = self.file, None
        if file:
            try:
                file.close()
            except OSError:
                pass


class CycleLog:
    """logs/chu_trinh_<day>.csv for Excel (Vietnamese settings: ';' between columns, ',' in numbers)."""
    HEAD = ["Bắt đầu", "Kết quả", "Tổng (giây)", "Dừng tại bước", "Lý do", "Thả X", "Thả Y", "Thời gian từng bước (giây)"]
    OK, STOPPED = "XONG", "DỪNG"

    def __init__(self, folder: Path):
        self.folder = folder
        self.steps = None       # [(name, start time)] of the running cycle
        self.began = None
        self.waiting = []       # (path, row) not written yet, for example while Excel holds the file
        self.day, self.done, self.stopped, self.seconds = "", 0, 0, 0.0
        self.load_today()

    def path(self, day: str) -> Path:
        return self.folder / f"chu_trinh_{day}.csv"

    def load_today(self):
        """Counts of today, also from before the program was restarted."""
        self.day = f"{datetime.now():%Y-%m-%d}"
        self.done, self.stopped, self.seconds = 0, 0, 0.0
        try:
            with open(self.path(self.day), encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file, delimiter=";"):
                    self.count(row.get("Kết quả"), float((row.get("Tổng (giây)") or "0").replace(",", ".")))
        except (OSError, ValueError, csv.Error):
            pass

    def count(self, result, seconds: float):
        if result == self.OK:
            self.done += 1
            self.seconds += seconds
        elif result == self.STOPPED:
            self.stopped += 1

    def step(self, index: int, name: str):
        """A step begins; step 0 begins a cycle."""
        now = time.monotonic()
        if index == 0:
            self.steps, self.began = [], datetime.now()
        if self.steps is not None:
            self.steps.append((name, now))

    def end(self, result: str, reason: str = "", place=None):
        if not self.steps:
            return
        now, steps, self.steps = time.monotonic(), self.steps, None
        times = [t for _, t in steps] + [now]
        total = now - times[0]
        if f"{datetime.now():%Y-%m-%d}" != self.day:
            self.load_today()
        self.count(result, total)
        self.waiting.append((self.path(self.day), [
            f"{self.began:%Y-%m-%d %H:%M:%S}", result, self.number(total),
            "" if result == self.OK else steps[-1][0], reason,
            *(self.number(v) for v in (place[:2] if place else ("", ""))),
            " | ".join(f"{name} {self.number(b - a)}" for (name, a), b in zip(steps, times[1:]))]))
        self.flush()

    @staticmethod
    def number(v) -> str:
        return v if v == "" else f"{v:.1f}".replace(".", ",")

    def flush(self) -> bool:
        """True when everything is on the disk."""
        try:
            while self.waiting:
                path, row = self.waiting[0]
                self.folder.mkdir(exist_ok=True)
                fresh = not path.exists() or path.stat().st_size == 0
                with open(path, "a", encoding="utf-8-sig" if fresh else "utf-8", newline="") as file:
                    csv.writer(file, delimiter=";").writerows([self.HEAD, row] if fresh else [row])
                self.waiting.pop(0)
        except OSError:
            return False
        return True

    def summary(self) -> str:
        text = f"Hôm nay: {self.done} chu trình xong, {self.stopped} lần bị dừng giữa chừng"
        if self.done:
            text += f", trung bình {self.seconds / self.done:.1f} giây mỗi vật"
        return text
