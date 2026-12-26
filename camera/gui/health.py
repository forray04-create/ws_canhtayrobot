"""Tab "Giám sát": is every thread still running at its normal rate, and the result of today's cycles."""
import time

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidgetItem

from common.rate_meter import RateMeter
from common.storage import LOG_DIR
from gui.controller import Controller

BEAT_MS = 100                         # the GUI thread measures itself with this timer
REFRESH_BEATS = 5                     # table update every 0.5 s
STUCK_S = 3.0                         # a thread that is on, but did nothing for this long
GUI_GAP_MS = 400                      # longer than this between two beats = the window did not react
GOOD, SLOW, STUCK, OFF = "#2e7d32", "#bf5500", "#c62828", "#616161"


class HealthView(Controller):
    MIN_HZ = {"Camera": 25.0, "Nhận diện": 3.0, "PLC": 5.0}  # below = "chậm"

    def __init__(self, panel):
        super().__init__(panel)
        self.beat = RateMeter()
        self.beats = 0
        self.stuck = set()  # names reported in the log
        self.timer = QTimer()
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(BEAT_MS)
        self.timer.timeout.connect(self.on_beat)

    def wire(self):
        self.ui.btnOpenLogs.clicked.connect(self.open_folder)
        self.timer.start()

    def setup_table(self):
        t = self.ui.tblHealth
        heads = ["Luồng", "Lần/giây", "Xử lý (ms)", "Khựng lâu nhất (ms)", "Tình trạng"]
        t.setColumnCount(len(heads))
        t.setHorizontalHeaderLabels(heads)
        t.verticalHeader().hide()
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        t.horizontalHeader().setStretchLastSection(True)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        t.setSelectionMode(QAbstractItemView.NoSelection)

    def on_beat(self):
        self.beat.tick()
        self.beats += 1
        if self.beats % REFRESH_BEATS == 0:
            self.refresh()

    def refresh(self):
        camera, vision, plc = self.panel.camera.thread, self.panel.vision.thread, self.panel.plc.thread
        gui = self.beat.read()
        rows = [("Giao diện", gui, "bị khựng", SLOW) if gui and gui.gap_ms > GUI_GAP_MS
                else ("Giao diện", gui, "tốt", GOOD),
                self.judge("Camera", camera),
                self.judge("Nhận diện", vision if vision and vision.source else None),
                self.judge("PLC", plc),
                self.esp32_row()]
        t = self.ui.tblHealth
        t.setRowCount(len(rows))
        for row, (name, rate, text, color) in enumerate(rows):
            numbers = (f"{rate.hz:.1f}", f"{rate.work_ms:.0f}" if rate.work_ms else "---", f"{rate.gap_ms:.0f}") if rate else ("---",) * 3
            for col, value in enumerate((name, *numbers, text)):
                item = QTableWidgetItem(value)
                if col == 4:
                    item.setForeground(QColor(color))
                t.setItem(row, col, item)
        cycles = self.panel.auto.cycles
        saved = cycles.flush()
        self.ui.lblCycles.setText(cycles.summary() + ("" if saved else "\nChưa ghi được file chu trình (đang mở trong Excel?). "
                                                      "Đóng file đó, chương trình sẽ tự ghi lại."))

    def judge(self, name: str, thread):
        """(name, Rate, text, colour) of a thread that has a RateMeter `rate`."""
        if thread is None:
            self.stuck.discard(name)
            return name, None, "tắt", OFF
        rate = thread.rate.read()
        if rate is None:
            return name, None, "đang khởi động...", SLOW
        if rate.age_s > STUCK_S:
            if name not in self.stuck:
                self.stuck.add(name)
                self.log(f"Giám sát: luồng {name} không chạy trong {STUCK_S:.0f} giây")
            return name, None, f"KẸT {rate.age_s:.0f} giây", STUCK
        if name in self.stuck:
            self.stuck.discard(name)
            self.log(f"Giám sát: luồng {name} chạy lại")
        slow = rate.hz < self.MIN_HZ[name]
        return name, rate, "chậm" if slow else "tốt", SLOW if slow else GOOD

    def esp32_row(self):
        """The ESP32 is quiet while the robot stands still, so silence alone is not an error."""
        if not self.panel.link.serial.isOpen():
            return "ESP32", None, "chưa kết nối", OFF
        last = self.panel.monitor.last_rx
        if not last:
            return "ESP32", None, "chưa trả lời", SLOW
        return "ESP32", None, f"trả lời cách đây {time.monotonic() - last:.0f} giây", GOOD

    def open_folder(self):
        LOG_DIR.mkdir(exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOG_DIR)))
