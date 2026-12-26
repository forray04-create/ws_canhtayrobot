"""Serial line to the ESP32: one text command per line."""
from PySide6.QtCore import QIODevice, QTimer
from PySide6.QtSerialPort import QSerialPort, QSerialPortInfo
from PySide6.QtWidgets import QMessageBox

from gui.controller import Controller

BAUD = 115200
TX_INTERVAL_MS = 80                   # spacing between queued lines (ESP32 RX buffer is small)


class Connection(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.serial = QSerialPort()
        self.serial.readyRead.connect(self.on_ready_read)
        self.serial.errorOccurred.connect(self.on_serial_error)
        self.rx_buffer = ""
        self.tx_queue = []
        self.tx_timer = QTimer()
        self.tx_timer.setInterval(TX_INTERVAL_MS)
        self.tx_timer.timeout.connect(self.flush_one)

    def wire(self):
        u = self.ui
        u.btnRefreshPorts.clicked.connect(self.refresh_ports)
        u.btnConnect.clicked.connect(self.toggle_connection)

    def set_connected(self, ok: bool):
        u = self.ui
        for w in (u.grpControl, u.grpJog, u.grpXyzJog, u.grpCoord, u.btnSavePoint, u.btnGotoPoint, u.btnPathCheck,
                  u.btnStart, u.txtCmd, u.btnCmdSend):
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
            self.panel.monitor.clear_motion()
            self.panel.speeds.axis_speed.clear()  # the ESP32 may restart before the next connection
            self.panel.monitor.j1_sign = None      # other firmware may be uploaded meanwhile
            self.panel.monitor.ranges.clear()
            self.panel.monitor.j5 = None
            self.panel.manual.pending_home_speed = None
            self.panel.manual.jog_request = self.panel.manual.jog_target = None
            self.panel.auto.disarm("mất kết nối ESP32")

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
        QTimer.singleShot(400, self.query_robot)

    def query_robot(self):
        if self.serial.isOpen():
            self.send("STATE", echo=False)  # is a fault already latched? -> CMD_FAULT
            self.send("CONFIG", echo=False)  # sign of joint 1, see frame_ok()
            self.send("XYZ", echo=False)
            self.send(self.panel.manual.J5_QUERY[self.arm.use_j5], echo=False)

    def reset_esp32(self):
        """Hard reset into the NORMAL program (same as esptool): IO0 high (DTR off), pulse EN low (RTS on)."""
        if not self.serial.isOpen():
            return
        self.tx_queue.clear()
        self.panel.manual.pending_home = False
        self.serial.setDataTerminalReady(False)
        self.serial.setRequestToSend(True)
        QTimer.singleShot(150, lambda: self.serial.isOpen() and self.serial.setRequestToSend(False))
        self.log("Reset ESP32 về chế độ chạy chương trình...")
        self.set_status("ĐANG KHỞI ĐỘNG LẠI ESP32...", "#bf5500")

    def on_serial_error(self, err):
        if err == QSerialPort.NoError:
            return
        if err == QSerialPort.ResourceError and self.serial.isOpen():  # cable unplugged
            self.log(f"Lỗi cổng COM: {self.serial.errorString()} -> ngắt kết nối")
            self.panel.monitor.fault = True  # the robot can no longer be controlled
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
        self.panel.manual.pending_home = False
        self.panel.manual.pending_home_speed = None
        self.panel.manual.jog_request = None
        self.panel.path.cancel(cmd)
        self.panel.auto.disarm(cmd)
        self.serial.write(f"\n{cmd}\n".encode("ascii"))
        self.serial.flush()
        self.log(f"> {cmd}")

    def on_ready_read(self):
        self.rx_buffer += self.serial.readAll().data().decode("utf-8", "replace")
        *lines, self.rx_buffer = self.rx_buffer.split("\n")
        for line in lines:
            line = line.strip("\r ")
            if line:
                self.panel.monitor.handle_line(line)
