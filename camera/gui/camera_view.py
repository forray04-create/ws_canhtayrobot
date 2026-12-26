"""Live picture, crop of the black table, snapshots and pictures for training the network."""
from datetime import datetime

import cv2
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import QMessageBox

from common.storage import CAPTURE_DIR, JsonFile
from gui.controller import Controller
from vision.belt_vision import AI_DIR
from vision.camera_device import CameraDevice
from vision.camera_thread import CameraThread
from vision.training_set import TrainingSet

# Black work table in the Logitech BRIO image, as fractions of width/height (x0, y0, x1, y1).
# On a 1280x720 frame: x 322..908, y 38..658 -> 586x620. Re-pick with "Chọn vùng bàn" if the camera moves.
SPEED_LOG_AFTER = 12  # the speed goes to the log once, after this many seconds (exposure is settled)
DEFAULT_ROI = (322 / 1280, 38 / 720, 908 / 1280, 658 / 720)


class ClickFilter(QObject):
    """Forwards left mouse clicks on a widget (the camera label) to a callback."""

    def __init__(self, callback):
        super().__init__()
        self.callback = callback

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            self.callback(ev.position())
        return False


class CameraView(Controller):
    def __init__(self, panel):
        super().__init__(panel)
        self.thread = None  # CameraThread while the preview runs
        self.roi_file = JsonFile("camera_roi.json")
        self.roi = self.load_roi()  # crop of the black work table (fractions of the frame)
        self.infos = 0  # speed reports since the camera was switched on, one per second
        self.picking = None  # list of clicked points while choosing a new crop
        self.training = TrainingSet(AI_DIR)
        # A shortcut of the window goes before the focused button, so SPACE cannot press a robot button.
        self.space = QShortcut(QKeySequence(Qt.Key_Space), self.ui)
        self.space.setAutoRepeat(False)
        self.space.setEnabled(False)
        self.click_filter = ClickFilter(self.on_click)
        self.ui.lblCamera.installEventFilter(self.click_filter)

    def wire(self):
        u = self.ui
        u.btnCamera.clicked.connect(self.toggle)
        u.btnSnapshot.clicked.connect(self.on_snapshot)
        u.btnTrainShot.clicked.connect(self.on_train_shot)
        self.space.activated.connect(self.on_train_shot)
        self.show_training("")
        u.chkCrop.toggled.connect(lambda _: self.apply_roi())
        u.btnPickRoi.clicked.connect(self.start_pick_roi)

    def active_roi(self):
        return self.roi if self.ui.chkCrop.isChecked() and self.picking is None else None

    def apply_roi(self):
        if self.thread:
            self.thread.roi = self.active_roi()

    def start_pick_roi(self):
        if not self.thread:
            return
        self.picking = []
        self.apply_roi()  # show the full frame while picking
        self.ui.btnPickRoi.setText("Click góc TRÊN-TRÁI của bàn...")
        self.log("Chọn vùng bàn: click góc TRÊN-TRÁI rồi góc DƯỚI-PHẢI của tấm bàn đen trên hình")

    def on_click(self, pos):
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
            self.roi_file.write([round(v, 5) for v in roi])
            self.log("Đã lưu vùng bàn: x {:.0%}-{:.0%}, y {:.0%}-{:.0%} của khung hình".format(
                roi[0], roi[2], roi[1], roi[3]))
            self.ui.chkCrop.setChecked(True)
        self.apply_roi()

    def refresh(self):
        cbo = self.ui.cboCamera
        cbo.clear()
        names = CameraDevice.names()
        for i, name in enumerate(names):
            cbo.addItem(f"{i}: {name}", i)
        if not names:  # pygrabber unavailable: still offer the first indexes
            for i in range(2):
                cbo.addItem(f"Camera {i}", i)
        for i, name in enumerate(names):  # prefer the Logitech BRIO over the laptop webcam
            if "logitech" in name.lower():
                cbo.setCurrentIndex(i)
                break

    def toggle(self):
        if self.thread:
            self.stop()
            return
        index = self.ui.cboCamera.currentData()
        if index is None:
            return
        self.picking = None
        self.thread = CameraThread(index, self.active_roi())
        self.thread.frame_ready.connect(self.on_frame)
        self.infos = 0
        self.thread.info.connect(self.on_info)
        self.thread.failed.connect(self.on_failed)
        self.thread.finished.connect(self.on_finished)
        self.thread.start()
        self.ui.btnCamera.setText("Tắt camera")
        self.ui.cboCamera.setEnabled(False)
        self.ui.lblCamInfo.setText(f"Đang mở camera {index}...")
        self.log(f"Bật camera {self.ui.cboCamera.currentText()}")
        self.panel.vision.update()

    def stop(self):
        if self.thread:
            self.thread.stop()
        self.on_finished()

    def on_finished(self):
        self.thread = None
        u = self.ui
        u.btnCamera.setText("Bật camera")
        u.cboCamera.setEnabled(True)
        u.btnSnapshot.setEnabled(False)
        u.btnTrainShot.setEnabled(False)
        self.space.setEnabled(False)
        u.btnPickRoi.setEnabled(False)
        u.btnPickRoi.setText("Chọn vùng bàn (click 2 góc)")
        self.picking = None
        u.lblCamera.clear()
        u.lblCamera.setText("Chưa có hình ảnh camera")
        u.lblCamInfo.setText("Camera: tắt")
        self.panel.vision.update()

    def on_failed(self, msg: str):
        self.log(f"Lỗi camera: {msg}")
        QMessageBox.warning(self.ui, "Camera", f"{msg}\nKiểm tra cáp USB, hoặc tắt chương trình khác đang dùng camera.")

    def on_info(self, text: str):
        if self.thread is None:
            return
        self.ui.lblCamInfo.setText(text)
        self.infos += 1
        if self.infos == SPEED_LOG_AFTER:
            self.log(text)

    def on_frame(self, img: QImage):
        if self.thread is None:  # late frame queued after the camera was switched off
            return
        lbl = self.ui.lblCamera
        lbl.setPixmap(QPixmap.fromImage(img).scaled(lbl.width() - 2, lbl.height() - 2,
                                                    Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.ui.btnSnapshot.setEnabled(True)
        self.ui.btnTrainShot.setEnabled(True)
        self.space.setEnabled(True)
        self.ui.btnPickRoi.setEnabled(True)

    def on_snapshot(self):
        frame = self.thread.last_frame if self.thread else None
        if frame is None:
            return
        CAPTURE_DIR.mkdir(exist_ok=True)
        path = CAPTURE_DIR / (datetime.now().strftime("snap_%Y%m%d_%H%M%S_%f")[:-3] + ".jpg")
        if cv2.imwrite(str(path), frame):
            self.log(f"Đã lưu ảnh: {path}")
        else:
            self.log(f"Lưu ảnh thất bại: {path}")

    def show_training(self, text: str, good: bool = True):
        self.ui.lblTrain.setText(f"{self.training.count}/{self.training.GOAL} ảnh" + (f" - {text}" if text else ""))
        self.ui.lblTrain.setStyleSheet("color: %s;" % ("#2e7d32" if good else "#c62828"))

    def on_train_shot(self):
        """Button or SPACE: the raw belt picture and its label go to the training data."""
        frame = self.thread.full_frame[0] if self.thread else None
        if frame is None:
            return
        try:
            if self.thread.correction is None or self.panel.vision.camera_problem:  # the belt would be cut out beside its place
                raise ValueError("chưa biết vị trí camera, hãy tích 'Nhận diện vật trên băng tải' và chờ vài giây")
            parts = self.training.add(frame)
        except (OSError, ValueError) as exc:
            self.show_training(f"KHÔNG lưu: {exc}", False)
            self.log(f"Dữ liệu train: không lưu, {exc}")
            return
        self.show_training(f"đã lưu, {parts} vật")
        self.log(f"Dữ liệu train: đã lưu ảnh {self.training.count}/{self.training.GOAL} ({parts} vật)")
        if self.training.count == self.training.GOAL:
            self.log(f"Đã đủ {self.training.GOAL} ảnh, có thể train lại")

    def load_roi(self):
        try:
            roi = tuple(float(v) for v in self.roi_file.read())
            if len(roi) == 4 and all(0.0 <= v <= 1.0 for v in roi):
                return roi
        except (OSError, ValueError, TypeError):
            pass
        return DEFAULT_ROI
