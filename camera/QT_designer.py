"""Robot control panel: loads main_window.ui (edit it in Qt Designer) and talks to the ESP32
firmware (src/main.cpp) over USB serial, 115200 baud, one text command per line.

Close the PlatformIO Serial Monitor first: only one program can open the COM port.
"""
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QFile, QIODevice, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtSerialPort import QSerialPort, QSerialPortInfo
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import QApplication, QMessageBox

from test_camera import list_cameras, open_camera  # same MJPG/DirectShow setup as the camera test

UI_FILE = Path(__file__).with_name("main_window.ui")
CAPTURE_DIR = Path(__file__).with_name("captures")
ROI_FILE = Path(__file__).with_name("camera_roi.json")
CAM_WIDTH, CAM_HEIGHT, CAM_FPS = 1280, 720, 30  # lighter than 1080p for a live preview
# Black work table in the Logitech BRIO image, as fractions of width/height (x0, y0, x1, y1).
# On a 1280x720 frame: x 322..908, y 38..658 -> 586x620. Re-pick with "Chọn vùng bàn" if the camera moves.
DEFAULT_ROI = (322 / 1280, 38 / 720, 908 / 1280, 658 / 720)
POINTS_FILE = Path(__file__).with_name("robot_points.json")  # saved points survive a restart
BAUD = 115200
HOME_POSE_CMD = "GOTO ALL 0 0 -90 0"  # = DEF_OFFSET in firmware (pose right after HOME)
TX_INTERVAL_MS = 80                   # spacing between queued lines (ESP32 RX buffer is small)

NUM = r"(-?\d+(?:\.\d+)?|nan|-?inf)"
RE_XYZ = re.compile(
    rf"\[XYZ\] X={NUM} Y={NUM} Z={NUM} mm BETA={NUM} deg \| cmd=\[{NUM} {NUM} {NUM} {NUM}\]")


class CameraThread(QThread):
    """Grabs frames in the background so serial/robot control in the GUI thread never stalls."""
    frame_ready = Signal(QImage)
    info = Signal(str)
    failed = Signal(str)

    def __init__(self, index: int, roi=None):
        super().__init__()
        self.index = index
        self.running = True
        self.roi = roi          # (x0, y0, x1, y1) fractions, or None = full frame; may change live
        self.last_frame = None  # newest BGR frame AFTER cropping (numpy), used for snapshots

    @staticmethod
    def crop(frame, roi):
        if not roi:
            return frame
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(roi, (w, h, w, h)))
        x0, x1 = max(0, min(x0, x1)), min(w, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(h, max(y0, y1))
        return frame[y0:y1, x0:x1] if x1 - x0 > 10 and y1 - y0 > 10 else frame

    def stop(self):
        self.running = False
        self.wait(3000)

    def run(self):
        try:
            cap = open_camera(self.index, CAM_WIDTH, CAM_HEIGHT, CAM_FPS)
        except Exception as exc:  # cv2 / DirectShow errors
            self.failed.emit(str(exc))
            return
        fails, count, t0 = 0, 0, time.perf_counter()
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails > 30:
                        self.failed.emit("Mất tín hiệu camera")
                        break
                    continue
                fails = 0
                frame = np.ascontiguousarray(self.crop(frame, self.roi))
                self.last_frame = frame
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                self.frame_ready.emit(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
                count += 1
                dt = time.perf_counter() - t0
                if dt >= 1.0:
                    self.info.emit(f"Camera {self.index}: {w}x{h}  {count / dt:.1f} FPS")
                    count, t0 = 0, time.perf_counter()
        finally:
            cap.release()


class ClickFilter(QObject):
    """Forwards left mouse clicks on a widget (the camera label) to a callback."""

    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            self.callback(ev.position())
        return False


def load_roi():
    try:
        roi = tuple(float(v) for v in json.loads(ROI_FILE.read_text(encoding="utf-8")))
        if len(roi) == 4 and all(0.0 <= v <= 1.0 for v in roi):
            return roi
    except (OSError, ValueError, TypeError):
        pass
    return DEFAULT_ROI


class RobotPanel:
    def __init__(self):
        ui_file = QFile(str(UI_FILE))
        ui_file.open(QFile.ReadOnly)
        self.ui = QUiLoader().load(ui_file)
        ui_file.close()
        self.ui.txtLog.setMaximumBlockCount(3000)

        # --- serial ---
        self.serial = QSerialPort()
        self.serial.readyRead.connect(self.on_ready_read)
        self.serial.errorOccurred.connect(self.on_serial_error)
        self.rx_buffer = ""
        self.tx_queue = []
        self.tx_timer = QTimer()
        self.tx_timer.setInterval(TX_INTERVAL_MS)
        self.tx_timer.timeout.connect(self.flush_one)
        self.xyz_timer = QTimer()          # refresh pose shortly after a move finishes
        self.xyz_timer.setSingleShot(True)
        self.xyz_timer.setInterval(400)
        self.xyz_timer.timeout.connect(lambda: self.send("XYZ", echo=False))

        self.home_wait_timer = QTimer()    # START: poll POS until the move to HOME has finished
        self.home_wait_timer.setInterval(500)
        self.home_wait_timer.timeout.connect(lambda: self.send("POS", echo=False))

        # --- state ---
        self.pending_path = False   # START: going to HOME first, path is sent when all axes idle
        self.pos_busy = {}          # joint id -> busy flag from the last POS reply
        self.pending_home = False   # ARM sent, waiting for [ARMED] to send HOME
        self.pending_save = False   # XYZ sent by "save point", next [XYZ] line becomes a point
        self.current = None         # (x, y, z, beta) from the last [XYZ] line
        self.points = []
        self.joint_labels = [self.ui.lblJ1, self.ui.lblJ2, self.ui.lblJ3, self.ui.lblJ4]

        self.cam = None             # CameraThread while the preview runs
        self.roi = load_roi()       # crop of the black work table (fractions of the frame)
        self.picking = None         # list of clicked points while choosing a new crop
        self.click_filter = ClickFilter(self.on_camera_click)
        self.ui.lblCamera.installEventFilter(self.click_filter)

        self.wire_buttons()
        self.refresh_ports()
        self.refresh_cameras()
        self.load_points()
        self.set_connected(False)

    # ---------------- wiring ----------------
    def wire_buttons(self):
        u = self.ui
        u.btnRefreshPorts.clicked.connect(self.refresh_ports)
        u.btnConnect.clicked.connect(self.toggle_connection)

        u.btnServoOn.clicked.connect(lambda: self.send("SERVO ALL ON"))
        u.btnReset.clicked.connect(lambda: self.send("CLEAR FAULT"))
        u.btnHome.clicked.connect(self.on_home)
        u.btnGoHome.clicked.connect(self.on_go_home)
        u.btnStart.clicked.connect(self.on_start)
        u.btnStop.clicked.connect(lambda: self.send_now("STOP"))
        u.btnEStop.clicked.connect(self.on_estop)

        for j in range(1, 5):
            getattr(u, f"btnJ{j}Minus").clicked.connect(lambda _=False, j=j: self.jog(j, -1))
            getattr(u, f"btnJ{j}Plus").clicked.connect(lambda _=False, j=j: self.jog(j, +1))

        u.btnReadXYZ.clicked.connect(lambda: self.send("XYZ"))
        u.btnIK.clicked.connect(lambda: self.send("IK " + self.spin_pose_text()))
        u.btnSend.clicked.connect(self.on_send)

        u.btnSavePoint.clicked.connect(self.on_save_point)
        u.btnAddPoint.clicked.connect(self.on_add_point)
        u.btnGotoPoint.clicked.connect(self.on_goto_point)
        u.btnUpPoint.clicked.connect(lambda: self.move_point(-1))
        u.btnDownPoint.clicked.connect(lambda: self.move_point(+1))
        u.btnDelPoint.clicked.connect(self.on_del_point)
        u.btnClearPoints.clicked.connect(self.on_clear_points)
        u.listPoints.itemDoubleClicked.connect(self.on_point_to_spins)
        u.btnPathCheck.clicked.connect(lambda: self.run_path(check_only=True))

        u.btnCmdSend.clicked.connect(self.on_raw_cmd)
        u.txtCmd.returnPressed.connect(self.on_raw_cmd)

        u.btnCamera.clicked.connect(self.toggle_camera)
        u.btnSnapshot.clicked.connect(self.on_snapshot)
        u.chkCrop.toggled.connect(lambda _: self.apply_roi())
        u.btnPickRoi.clicked.connect(self.start_pick_roi)

    # ---------------- camera crop (black table) ----------------
    def active_roi(self):
        return self.roi if self.ui.chkCrop.isChecked() and self.picking is None else None

    def apply_roi(self):
        if self.cam:
            self.cam.roi = self.active_roi()

    def start_pick_roi(self):
        if not self.cam:
            return
        self.picking = []
        self.apply_roi()  # show the full frame while picking
        self.ui.btnPickRoi.setText("Click góc TRÊN-TRÁI của bàn...")
        self.log("Chọn vùng bàn: click góc TRÊN-TRÁI rồi góc DƯỚI-PHẢI của tấm bàn đen trên hình")

    def on_camera_click(self, pos):
        if self.picking is None:
            return
        lbl = self.ui.lblCamera
        pix = lbl.pixmap()
        if pix is None or pix.isNull():
            return
        ox, oy = (lbl.width() - pix.width()) / 2, (lbl.height() - pix.height()) / 2  # pixmap is centered
        fx, fy = (pos.x() - ox) / pix.width(), (pos.y() - oy) / pix.height()
        if not (0 <= fx <= 1 and 0 <= fy <= 1):
            return
        self.picking.append((fx, fy))
        if len(self.picking) == 1:
            self.ui.btnPickRoi.setText("Click góc DƯỚI-PHẢI của bàn...")
            return
        (ax, ay), (bx, by) = self.picking
        self.picking = None
        self.ui.btnPickRoi.setText("Chọn vùng bàn (click 2 góc)")
        roi = (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
        if roi[2] - roi[0] < 0.05 or roi[3] - roi[1] < 0.05:
            self.log("Vùng chọn quá nhỏ -> giữ vùng cũ")
        else:
            self.roi = roi
            ROI_FILE.write_text(json.dumps([round(v, 5) for v in roi]), encoding="utf-8")
            self.log("Đã lưu vùng bàn: x {:.0%}-{:.0%}, y {:.0%}-{:.0%} của khung hình".format(
                roi[0], roi[2], roi[1], roi[3]))
            self.ui.chkCrop.setChecked(True)
        self.apply_roi()

    # ---------------- camera ----------------
    def refresh_cameras(self):
        cbo = self.ui.cboCamera
        cbo.clear()
        names = list_cameras()
        for i, name in enumerate(names):
            cbo.addItem(f"{i}: {name}", i)
        if not names:  # pygrabber unavailable: still offer the first indexes
            for i in range(2):
                cbo.addItem(f"Camera {i}", i)
        for i, name in enumerate(names):  # prefer the Logitech BRIO over the laptop webcam
            if "logitech" in name.lower():
                cbo.setCurrentIndex(i)
                break

    def toggle_camera(self):
        if self.cam:
            self.stop_camera()
            return
        index = self.ui.cboCamera.currentData()
        if index is None:
            return
        self.picking = None
        self.cam = CameraThread(index, self.active_roi())
        self.cam.frame_ready.connect(self.on_frame)
        self.cam.info.connect(self.ui.lblCamInfo.setText)
        self.cam.failed.connect(self.on_camera_failed)
        self.cam.finished.connect(self.on_camera_finished)
        self.cam.start()
        self.ui.btnCamera.setText("Tắt camera")
        self.ui.cboCamera.setEnabled(False)
        self.ui.lblCamInfo.setText(f"Đang mở camera {index}...")
        self.log(f"Bật camera {self.ui.cboCamera.currentText()}")

    def stop_camera(self):
        if self.cam:
            self.cam.stop()
        self.on_camera_finished()

    def on_camera_finished(self):
        self.cam = None
        u = self.ui
        u.btnCamera.setText("Bật camera")
        u.cboCamera.setEnabled(True)
        u.btnSnapshot.setEnabled(False)
        u.btnPickRoi.setEnabled(False)
        u.btnPickRoi.setText("Chọn vùng bàn (click 2 góc)")
        self.picking = None
        u.lblCamera.clear()
        u.lblCamera.setText("Chưa có hình ảnh camera")
        u.lblCamInfo.setText("Camera: tắt")

    def on_camera_failed(self, msg: str):
        self.log(f"Lỗi camera: {msg}")
        QMessageBox.warning(self.ui, "Camera", f"{msg}\nKiểm tra cáp USB, hoặc tắt chương trình khác đang dùng camera.")

    def on_frame(self, img: QImage):
        if self.cam is None:  # late frame queued after the camera was switched off
            return
        lbl = self.ui.lblCamera
        lbl.setPixmap(QPixmap.fromImage(img).scaled(lbl.width() - 2, lbl.height() - 2,
                                                    Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.ui.btnSnapshot.setEnabled(True)
        self.ui.btnPickRoi.setEnabled(True)

    def on_snapshot(self):
        frame = self.cam.last_frame if self.cam else None
        if frame is None:
            return
        CAPTURE_DIR.mkdir(exist_ok=True)
        path = CAPTURE_DIR / (datetime.now().strftime("snap_%Y%m%d_%H%M%S_%f")[:-3] + ".jpg")
        if cv2.imwrite(str(path), frame):
            self.log(f"Đã lưu ảnh: {path}")
        else:
            self.log(f"Lưu ảnh thất bại: {path}")

    # ---------------- helpers ----------------
    def log(self, msg: str):
        self.ui.txtLog.appendPlainText(f"[{datetime.now():%H:%M:%S}] {msg}")

    def set_status(self, text: str, color: str):
        self.ui.lblStatus.setText(f"● {text}")
        self.ui.lblStatus.setStyleSheet(f"font-weight: bold; font-size: 14px; color: {color};")
        self.ui.statusbar.showMessage(text, 5000)

    def set_connected(self, ok: bool):
        u = self.ui
        for w in (u.grpControl, u.grpJog, u.grpCoord, u.btnSavePoint, u.btnGotoPoint, u.btnPathCheck,
                  u.txtCmd, u.btnCmdSend):
            w.setEnabled(ok)
        u.cboPort.setEnabled(not ok)
        u.btnRefreshPorts.setEnabled(not ok)
        u.btnConnect.setText("Ngắt kết nối" if ok else "Kết nối")
        u.lblConn.setText(f"● {self.serial.portName()}" if ok else "● Chưa kết nối")
        u.lblConn.setStyleSheet(f"font-weight: bold; color: {'#2e7d32' if ok else '#c62828'};")
        if ok:
            self.set_status("ĐÃ KẾT NỐI", "#1565c0")
        else:
            self.set_status("CHƯA KẾT NỐI", "#616161")

    def confirm(self, title: str, text: str) -> bool:
        return QMessageBox.question(self.ui, title, text) == QMessageBox.Yes

    def spin_pose(self):
        u = self.ui
        return u.spinX.value(), u.spinY.value(), u.spinZ.value(), u.spinBeta.value()

    def spin_pose_text(self):
        return " ".join(f"{v:.2f}" for v in self.spin_pose())

    # ---------------- serial ----------------
    def refresh_ports(self):
        self.ui.cboPort.clear()
        for info in QSerialPortInfo.availablePorts():
            self.ui.cboPort.addItem(f"{info.portName()}  ({info.description()})", info.portName())
        if not self.ui.cboPort.count():
            self.log("Không tìm thấy cổng COM nào. Kiểm tra cáp USB.")

    def toggle_connection(self):
        if self.serial.isOpen():
            self.tx_queue.clear()
            self.tx_timer.stop()
            self.serial.close()
            self.set_connected(False)
            self.log("Đã ngắt kết nối")
            return
        port = self.ui.cboPort.currentData()
        if not port:
            QMessageBox.warning(self.ui, "Kết nối", "Chưa chọn cổng COM.")
            return
        self.serial.setPortName(port)
        self.serial.setBaudRate(BAUD)
        if not self.serial.open(QIODevice.ReadWrite):
            QMessageBox.critical(self.ui, "Kết nối",
                                 f"Không mở được {port}: {self.serial.errorString()}\n"
                                 "Đóng Serial Monitor của PlatformIO rồi thử lại.")
            return
        # DTR/RTS drive IO0/EN on the ESP32 board. Opening the port can leave the chip in the
        # bootloader ("waiting for download"); handle_line() then calls reset_esp32().
        self.serial.setDataTerminalReady(False)
        self.serial.setRequestToSend(False)
        self.rx_buffer = ""
        self.set_connected(True)
        self.log(f"Đã kết nối {port} @ {BAUD}")
        QTimer.singleShot(400, lambda: self.send("XYZ", echo=False))

    def reset_esp32(self):
        """Hard reset into the NORMAL program (same as esptool): IO0 high (DTR off), pulse EN low (RTS on)."""
        if not self.serial.isOpen():
            return
        self.tx_queue.clear()
        self.pending_home = False
        self.serial.setDataTerminalReady(False)
        self.serial.setRequestToSend(True)
        QTimer.singleShot(150, lambda: self.serial.isOpen() and self.serial.setRequestToSend(False))
        self.log("Reset ESP32 về chế độ chạy chương trình...")
        self.set_status("ĐANG KHỞI ĐỘNG LẠI ESP32...", "#ef6c00")

    def on_serial_error(self, err):
        if err == QSerialPort.NoError:
            return
        if err == QSerialPort.ResourceError and self.serial.isOpen():  # cable unplugged
            self.log(f"Lỗi cổng COM: {self.serial.errorString()} -> ngắt kết nối")
            self.serial.close()
            self.set_connected(False)

    def send(self, cmd: str, echo: bool = True):
        if not self.serial.isOpen():
            self.log("Chưa kết nối ESP32")
            return
        self.tx_queue.append(cmd)
        if echo:
            self.log(f"> {cmd}")
        if not self.tx_timer.isActive():
            self.flush_one()
            self.tx_timer.start()

    def flush_one(self):
        if not self.tx_queue or not self.serial.isOpen():
            self.tx_timer.stop()
            return
        self.serial.write((self.tx_queue.pop(0) + "\n").encode("ascii", "replace"))

    def send_now(self, cmd: str):
        """STOP / ESTOP: drop everything queued and send immediately."""
        if not self.serial.isOpen():
            QMessageBox.warning(self.ui, cmd, "Chưa kết nối ESP32! Dùng nút E-stop phần cứng.")
            return
        self.tx_queue.clear()
        self.pending_home = False
        self.cancel_pending_path(cmd)
        self.serial.write(f"\n{cmd}\n".encode("ascii"))
        self.serial.flush()
        self.log(f"> {cmd}")

    def on_ready_read(self):
        self.rx_buffer += self.serial.readAll().data().decode("utf-8", "replace")
        *lines, self.rx_buffer = self.rx_buffer.split("\n")
        for line in lines:
            line = line.strip("\r ")
            if line:
                self.handle_line(line)

    # ---------------- firmware responses ----------------
    def cancel_pending_path(self, reason: str):
        if self.pending_path:
            self.pending_path = False
            self.home_wait_timer.stop()
            self.log(f"Hủy chạy quỹ đạo: {reason}")

    def handle_line(self, line: str):
        if self.pending_path:
            m = re.match(r"\[POS ID(\d)\] homed=\d busy=(\d)", line)
            if m:  # silent polling while the robot returns HOME
                self.pos_busy[int(m.group(1))] = m.group(2) == "1"
                if len(self.pos_busy) == 4 and not any(self.pos_busy.values()):
                    self.pending_path = False
                    self.home_wait_timer.stop()
                    self.log("Đã về HOME -> gửi quỹ đạo")
                    self.send_path("PATH RUN")
                return
            if (line.startswith(("[ANGLE", "[GOTO ALL]", "[BUSY]", "[LOCK]", "[FAULT]", "[STOP]"))
                    and "already at target" not in line):
                self.cancel_pending_path(line)
        self.log(line)
        m = RE_XYZ.search(line)
        if m:
            v = [float(g) for g in m.groups()]
            self.current = tuple(v[:4])
            self.ui.lblCurXYZ.setText(f"Hiện tại: X={v[0]:.2f}  Y={v[1]:.2f}  Z={v[2]:.2f}  BETA={v[3]:.2f}")
            for lbl, deg in zip(self.joint_labels, v[4:]):
                lbl.setText(f"{deg:8.2f} °")
            if self.pending_save:
                self.pending_save = False
                self.add_point(*self.current)
            return
        if "[ARMED]" in line and self.pending_home:
            self.pending_home = False
            self.send("HOME")
            self.set_status("ĐANG HOME...", "#6a1b9a")
        elif self.pending_home and ("[LOCK]" in line or "ARM first" in line or "[ARM] expired" in line):
            self.pending_home = False
            self.set_status(f"HOME BỊ CHẶN: {line}", "#ef6c00")
        elif "FAULT latched" in line:
            self.set_status("FAULT đang chốt – bấm Reset lỗi (CLEAR FAULT) trước", "#c62828")
        elif "[HOME COMPLETE]" in line or "all axes already homed" in line:
            self.set_status("ĐÃ HOME", "#2e7d32")
            self.send("XYZ", echo=False)
        elif "[FAULT]" in line:
            self.pending_home = False
            self.set_status("LỖI (FAULT) – xem log, rồi Reset lỗi", "#c62828")
        elif line.startswith("[PATH] RUN"):
            self.set_status("ĐANG CHẠY QUỸ ĐẠO", "#2e7d32")
        elif line.startswith("[PATH] DONE"):
            self.set_status("QUỸ ĐẠO XONG", "#2e7d32")
        elif line.startswith("[PATH] ABORTED"):
            self.set_status("QUỸ ĐẠO BỊ DỪNG", "#ef6c00")
        elif line.startswith("[DONE ID"):
            self.xyz_timer.start()
        elif line.startswith("[STOP]"):
            self.set_status("ĐÃ DỪNG – bấm Reset lỗi để chạy tiếp", "#ef6c00")
        elif line.startswith("[CLEAR FAULT] controller reset"):
            self.set_status("SẴN SÀNG", "#1565c0")
        elif "waiting for download" in line:
            self.log("ESP32 đang kẹt ở chế độ NẠP FIRMWARE (do DTR/RTS khi mở cổng) -> tự reset")
            self.reset_esp32()
        elif "=== FASTECH" in line:
            self.set_status("ESP32 VỪA KHỞI ĐỘNG LẠI – cần SERVO ON + SET HOME", "#ef6c00")

    # ---------------- control ----------------
    def on_home(self):
        all_axes = self.ui.chkRehomeAll.isChecked()
        if not self.confirm("SET HOME", "Robot sẽ chuyển động để tìm cảm biến ORG"
                            + (" (cả 4 trục)" if all_axes else " (các trục chưa home)")
                            + ".\nĐứng cạnh nút E-stop phần cứng. Tiếp tục?"):
            return
        if all_axes:
            self.send("UNHOME ALL")
        self.send("ARM")
        self.pending_home = True

    def on_go_home(self):
        if self.confirm("Về HOME", "Đưa robot về tư thế HOME (GOTO ALL 0 0 -90 0)?"):
            self.send(HOME_POSE_CMD)

    def on_estop(self):
        self.send_now("ESTOP")
        self.set_status("DỪNG KHẨN CẤP – bấm Reset lỗi", "#c62828")

    def jog(self, joint: int, sign: int):
        step = self.ui.spinJogStep.value() * sign
        self.send(f"MOVE {joint} {step:.2f}")

    def on_send(self):
        x, y, z, b = self.spin_pose()
        if self.confirm("GOTOXYZ", f"Đi tới X={x:.2f} Y={y:.2f} Z={z:.2f} BETA={b:.2f}?"):
            self.send("GOTOXYZ " + self.spin_pose_text())

    def on_raw_cmd(self):
        text = self.ui.txtCmd.text().strip()
        if text:
            self.send(text.upper())
            self.ui.txtCmd.clear()

    # ---------------- points / path ----------------
    def load_points(self):
        try:
            self.points = [tuple(p) for p in json.loads(POINTS_FILE.read_text(encoding="utf-8"))]
        except (OSError, ValueError):
            self.points = []
        self.refresh_points()

    def save_points(self):
        POINTS_FILE.write_text(json.dumps(self.points, indent=1), encoding="utf-8")

    def refresh_points(self, select: int = -1):
        lst = self.ui.listPoints
        lst.clear()
        for i, (x, y, z, b) in enumerate(self.points, 1):
            lst.addItem(f"P{i}:  X={x:8.2f}  Y={y:8.2f}  Z={z:8.2f}  BETA={b:6.2f}")
        if 0 <= select < lst.count():
            lst.setCurrentRow(select)

    def add_point(self, x, y, z, b):
        if len(self.points) >= 10:
            QMessageBox.warning(self.ui, "Lưu điểm", "Tối đa 10 điểm (giới hạn của firmware).")
            return
        self.points.append((round(x, 2), round(y, 2), round(z, 2), round(b, 2)))
        self.save_points()
        self.refresh_points(len(self.points) - 1)
        self.log(f"Đã lưu P{len(self.points)}: X={x:.2f} Y={y:.2f} Z={z:.2f} BETA={b:.2f}")

    def on_save_point(self):
        self.pending_save = True
        self.send("XYZ")

    def on_add_point(self):
        self.add_point(*self.spin_pose())

    def selected_index(self):
        i = self.ui.listPoints.currentRow()
        return i if 0 <= i < len(self.points) else None

    def on_point_to_spins(self, *_):
        i = self.selected_index()
        if i is None:
            return
        u = self.ui
        for spin, v in zip((u.spinX, u.spinY, u.spinZ, u.spinBeta), self.points[i]):
            spin.setValue(v)

    def on_goto_point(self):
        i = self.selected_index()
        if i is None:
            QMessageBox.information(self.ui, "Đi tới điểm", "Chọn một điểm trong danh sách trước.")
            return
        x, y, z, b = self.points[i]
        if self.confirm("Đi tới điểm", f"Đi tới P{i + 1}: X={x} Y={y} Z={z} BETA={b}?"):
            self.send(f"GOTOXYZ {x:.2f} {y:.2f} {z:.2f} {b:.2f}")

    def move_point(self, d: int):
        i = self.selected_index()
        if i is None or not 0 <= i + d < len(self.points):
            return
        self.points[i], self.points[i + d] = self.points[i + d], self.points[i]
        self.save_points()
        self.refresh_points(i + d)

    def on_del_point(self):
        i = self.selected_index()
        if i is not None:
            del self.points[i]
            self.save_points()
            self.refresh_points(min(i, len(self.points) - 1))

    def on_clear_points(self):
        if self.points and self.confirm("Xóa điểm", "Xóa tất cả các điểm đã lưu?"):
            self.points = []
            self.save_points()
            self.refresh_points()

    def run_path(self, check_only: bool):
        if not self.points:
            QMessageBox.information(self.ui, "Quỹ đạo", "Chưa có điểm nào. Bấm 'Lưu vị trí hiện tại'.")
            return
        if check_only:
            self.send_path("PATH CHECK")
            return
        if not self.confirm(
                "START", f"Robot sẽ VỀ HOME trước, rồi chạy quỹ đạo đường thẳng qua {len(self.points)} điểm, "
                         f"{self.ui.spinPathSpeed.value():.0f} mm/s.\nĐứng cạnh nút E-stop phần cứng. Tiếp tục?"):
            return
        # Path always starts from HOME: GOTO HOME, wait until every axis is idle (POS), then PATH RUN.
        self.pending_path = True
        self.pos_busy = {}
        self.send(HOME_POSE_CMD)
        self.home_wait_timer.start()
        self.set_status("ĐANG VỀ HOME TRƯỚC KHI CHẠY QUỸ ĐẠO", "#2e7d32")

    def send_path(self, final_cmd: str):
        self.send("WP CLEAR")
        for x, y, z, b in self.points:
            self.send(f"WP ADD {x:.2f} {y:.2f} {z:.2f} {b:.2f}")
        self.send(f"PATH STEP {self.ui.spinPathStep.value():.1f}")
        self.send(f"PATH SPEED {self.ui.spinPathSpeed.value():.1f}")
        self.send(final_cmd)

    def on_start(self):
        self.run_path(check_only=False)

    def shutdown(self):
        if self.cam:
            self.cam.stop()
        if self.serial.isOpen():
            self.serial.close()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    panel = RobotPanel()
    app.aboutToQuit.connect(panel.shutdown)
    panel.ui.show()
    sys.exit(app.exec())
