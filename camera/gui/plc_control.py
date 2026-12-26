"""PLC connection, valve buttons and the robot state for the PLC (DB5)."""
import time

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from gui.controller import Controller, PATH_PROBE
from plc.plc_valve import PlcValveThread

PLC_SYNC_MS = 100                     # how often the robot state is handed to the PLC thread
SILENCE_S = 6.0                       # moving axes report every 2-3 s; longer silence = a line was lost


class PlcControl(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.thread = None  # PlcValveThread while connected / connecting
        self.status = None  # last ValveStatus, to log only changes
        self.valve_text = ""
        self.sync_timer = QTimer()
        self.sync_timer.setInterval(PLC_SYNC_MS)
        self.sync_timer.timeout.connect(self.sync)
        self.sync_timer.start()

    def wire(self):
        u = self.ui
        u.btnPlcConnect.clicked.connect(self.toggle)
        u.txtPlcIp.returnPressed.connect(self.toggle)
        u.btnValveOpen.clicked.connect(lambda: self.on_valve(True))
        u.btnValveClose.clicked.connect(self.on_valve_release)

    def sync(self):
        manual = self.status is not None and self.panel.auto.state is None  # not during a cycle
        self.ui.btnValveOpen.setEnabled(manual)
        self.ui.btnValveClose.setEnabled(manual)
        if time.monotonic() - self.panel.monitor.last_rx > SILENCE_S and self.panel.link.serial.isOpen() and self.panel.auto.state is None:
            if self.panel.monitor.path_running:
                self.panel.monitor.last_rx = time.monotonic()  # ask again after another SILENCE_S
                self.panel.link.send(PATH_PROBE, echo=False)
            elif self.panel.monitor.axes_moving or self.panel.monitor.homing:
                self.panel.monitor.clear_motion()
        if self.thread:
            self.thread.set_robot(self.panel.monitor.running(), self.panel.monitor.fault)

    def toggle(self):
        u = self.ui
        if self.thread:
            self.thread.stop()  # finished -> on_plc_finished
            u.btnPlcConnect.setEnabled(False)
            return
        ip = u.txtPlcIp.text().strip()
        if not ip:
            QMessageBox.warning(self.ui, "PLC", "Chưa nhập địa chỉ IP của PLC.")
            return
        self.thread = PlcValveThread(ip)
        self.thread.connected.connect(self.on_connected)
        self.thread.status.connect(self.on_status)
        self.thread.failed.connect(self.on_failed)
        self.thread.finished.connect(self.on_finished)
        u.txtPlcIp.setEnabled(False)
        u.btnPlcConnect.setText("Hủy")
        u.lblPlcConn.setText("● Đang kết nối...")
        u.lblPlcConn.setStyleSheet("font-weight: bold; color: #bf5500;")
        self.log(f"Đang kết nối PLC {ip}...")
        self.thread.start()

    def on_connected(self):
        u = self.ui
        u.btnPlcConnect.setText("Ngắt PLC")
        u.lblPlcConn.setText("● Đã kết nối")
        u.lblPlcConn.setStyleSheet("font-weight: bold; color: #2e7d32;")
        self.log(f"Đã kết nối PLC {self.thread.ip}")

    def on_failed(self, msg: str):
        self.log(f"Lỗi PLC: {msg}")
        self.log("Kiểm tra IP, cáp mạng, PUT/GET và DB5 đã bỏ 'Optimized block access'.")

    def on_finished(self):
        self.thread = None
        self.status = None
        self.valve_text = ""
        self.panel.auto.sensor = None
        self.panel.auto.disarm("mất kết nối PLC")
        u = self.ui
        u.lblSensor.setText("Cảm biến: ---")
        u.lblRobotRun.setText("Robot: --- (TT_RUN)")
        u.lblRobotRun.setStyleSheet("font-weight: bold; font-size: 14px; color: #616161;")
        u.txtPlcIp.setEnabled(True)
        u.btnPlcConnect.setEnabled(True)
        u.btnPlcConnect.setText("Kết nối PLC")
        u.lblPlcConn.setText("● Chưa kết nối")
        u.lblPlcConn.setStyleSheet("font-weight: bold; color: #c62828;")
        u.lblValve.setText("Van: không rõ (mất kết nối PLC)")
        u.lblValve.setStyleSheet("font-weight: bold; font-size: 14px; color: #616161;")
        self.log("Đã ngắt PLC. Van giữ theo lệnh cuối cùng.")

    def on_valve(self, open_: bool):
        if self.thread:
            self.thread.set_valve(open_)
            self.log(f"> PLC: {'MỞ' if open_ else 'ĐÓNG'} VAN")

    def on_valve_release(self):
        if self.confirm("Nhả vật", "Vật đang hút sẽ rơi. Đóng van?"):
            self.on_valve(False)

    def on_status(self, st):
        if st == self.status:
            return
        self.status = st
        self.panel.auto.on_sensor(st)
        text, color = ("Robot: ĐANG CHẠY", "#2e7d32") if st.run else ("Robot: DỪNG", "#1565c0")
        if st.cmd_fault:
            text, color = f"{text} | ROBOT LỖI (đã gửi CMD_FAULT)", "#c62828"
        self.ui.lblRobotRun.setText(text)
        self.ui.lblRobotRun.setStyleSheet(f"font-weight: bold; font-size: 14px; color: {color};")
        text, color = ("Van: ĐANG MỞ", "#2e7d32") if st.is_open else ("Van: ĐANG ĐÓNG", "#1565c0")
        if st.cmd != st.is_open:
            text, color = f"{text} (chờ {'mở' if st.cmd else 'đóng'}...)", "#bf5500"
        if st.fault:
            text, color = f"{text} | PLC BÁO LỖI (TT_FAULT)", "#c62828"
        self.ui.lblValve.setText(text)
        self.ui.lblValve.setStyleSheet(f"font-weight: bold; font-size: 14px; color: {color};")
        if text != self.valve_text:  # a sensor change alone is not a valve message
            self.valve_text = text
            self.log(f"PLC: {text}")
