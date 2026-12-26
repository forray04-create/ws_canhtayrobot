"""The control panel: loads main_window.ui (edit it in Qt Designer) and creates the class for each part."""
import sys
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QFile
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QMessageBox

from common.records import TextLog
from common.storage import LOG_DIR
from gui.auto_cycle import AutoCycle
from gui.belt_map_control import BeltMapControl
from gui.box_control import BoxControl
from gui.camera_view import CameraView
from gui.connection import Connection
from gui.health import HealthView
from gui.manual_control import ManualControl
from gui.parts_view import PartsView
from gui.path_runner import PathRunner
from gui.plc_control import PlcControl
from gui.point_list import PointList
from gui.robot_monitor import RobotMonitor
from gui.speed_settings import SpeedSettings
from placing.box_cells import BoxCells
from placing.box_reference import BoxReference
from robot.arm import RobotArm

UI_FILE = Path(__file__).with_name("main_window.ui")


class RobotPanel:
    def __init__(self):
        ui_file = QFile(str(UI_FILE))
        ui_file.open(QFile.ReadOnly)
        self.ui = QUiLoader().load(ui_file)
        ui_file.close()
        self.ui.txtLog.setMaximumBlockCount(3000)
        self.arm = RobotArm()
        self.text_log = TextLog(LOG_DIR)
        self.last_crash = ""

        self.link = Connection(self)            # ESP32, serial line
        self.monitor = RobotMonitor(self)       # what the robot is doing
        self.speeds = SpeedSettings(self)
        self.manual = ManualControl(self)
        self.points = PointList(self)
        self.path = PathRunner(self)
        self.plc = PlcControl(self)
        self.auto = AutoCycle(self)
        self.camera = CameraView(self)
        self.vision = PartsView(self)           # parts on the belt
        self.belt = BeltMapControl(self)        # belt -> robot coordinates
        self.box = BoxControl(self)             # white box and its cells
        self.health = HealthView(self)          # rates of the threads, cycle statistics
        self.start()

    def start(self):
        """Fills the window. The order matters: widgets get their values before they are connected."""
        u = self.ui
        self.vision.setup_table()
        self.health.setup_table()
        u.cboBoxMode.addItems(["Kiểm tra hộp, thả tại P6", "Thả theo vị trí hộp", "Không kiểm tra hộp",
                               f"Xếp lần lượt vào {BoxCells.COUNT} ô"])
        u.cboBoxMode.setCurrentIndex(BoxReference.MODES.index(self.box.ref.mode))
        u.spinPartHeight.setValue(self.box.cells.height)
        u.spinBoxHeight.setValue(self.box.cells.box_height)
        self.belt.refresh()
        self.speeds.load()
        for part in (self.link, self.monitor, self.speeds, self.manual, self.points, self.path, self.plc, self.auto,
                     self.camera, self.vision, self.belt, self.box, self.health):
            part.wire()
        self.link.refresh_ports()
        self.camera.refresh()
        self.points.load()
        self.link.set_connected(False)
        self.box.refresh_cells()

    def log(self, msg: str):
        self.ui.txtLog.appendPlainText(f"[{datetime.now():%H:%M:%S}] {msg}")
        self.text_log.write(msg)

    def on_crash(self, kind, exc, tb):
        """sys.excepthook: an error in the program itself. Without this it is lost with the console window."""
        sys.__excepthook__(kind, exc, tb)
        text = "".join(traceback.format_exception(kind, exc, tb))
        if text != self.last_crash:  # a timer can repeat the same error many times per second
            self.last_crash = text
            self.log(f"LỖI CHƯƠNG TRÌNH: {kind.__name__}: {exc} (chi tiết trong thư mục logs)")
            self.text_log.write(text)

    def set_status(self, text: str, color: str):
        self.ui.lblStatus.setText(f"● {text}")
        self.ui.lblStatus.setStyleSheet(f"font-weight: bold; font-size: 14px; color: {color};")
        self.ui.statusbar.showMessage(text, 5000)

    def confirm(self, title: str, text: str) -> bool:
        return QMessageBox.question(self.ui, title, text) == QMessageBox.Yes

    def shutdown(self):
        if self.plc.thread:
            self.plc.thread.stop()
            self.plc.thread.wait(8000)  # longer than the connect timeout
        if self.vision.thread:
            self.vision.thread.stop()
        if self.camera.thread:
            self.camera.thread.stop()
        if self.link.serial.isOpen():
            self.link.serial.close()
        self.auto.cycles.flush()
        self.text_log.close()
