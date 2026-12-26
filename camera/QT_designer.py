"""Starts the robot control panel. Close the PlatformIO Serial Monitor first: only one program can open the
COM port.

  gui/      the window (main_window.ui) and one class per part of it, put together in panel.py
  robot/    arm geometry (RobotArm) and routes (RoutePlanner)
  vision/   camera, parts on the belt, white box
  placing/  camera -> robot coordinates, box position, cells
  plc/      Siemens S7-1200
  common/   reading and writing the files in data/
  logs/     log of every day and one table line per automatic cycle
  data/     saved points, speeds, belt map, box
  tools/    small programs that are started on their own
"""

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from common.storage import adopt_old_files
from gui.panel import RobotPanel


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # the colours in main_window.ui are made for a light window
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    moved = adopt_old_files()  # before the panel reads them
    panel = RobotPanel()
    sys.excepthook = panel.on_crash
    if moved:
        panel.log("Đã chuyển vào thư mục data: " + ", ".join(moved))
    app.aboutToQuit.connect(panel.shutdown)
    panel.ui.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
