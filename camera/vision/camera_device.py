"""Finding and opening a USB camera."""
import sys

import cv2


class CameraDevice:
    @staticmethod
    def names():
        """Trả về danh sách tên camera theo đúng thứ tự index của DirectShow (Windows)."""
        try:
            from pygrabber.dshow_graph import FilterGraph
            return FilterGraph().get_input_devices()
        except Exception as e:
            print(f"[WARN] Không liệt kê được camera ({e})")
            return []

    @staticmethod
    def open(index, width, height, fps):
        # BRIO qua USB 2.0, 1280x720: ảnh không nén (YUY2) chỉ được 10 FPS, ảnh nén MJPG được 30-60 FPS.
        # MJPG phải đặt SAU CÙNG: với DirectShow, mỗi lần đặt kích thước hoặc FPS, OpenCV mở lại camera
        # và quên MJPG (quay về YUY2).
        params = []
        if fps > 0:
            params += [cv2.CAP_PROP_FPS, fps]
        if width > 0:
            params += [cv2.CAP_PROP_FRAME_WIDTH, width]
        if height > 0:
            params += [cv2.CAP_PROP_FRAME_HEIGHT, height]
        params += [cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")]

        # Trên Windows dùng CAP_DSHOW để mở camera nhanh hơn
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        cap = cv2.VideoCapture(index, backend, params)
        if not cap.isOpened():
            cap = cv2.VideoCapture(index, cv2.CAP_ANY, params)  # thử lại với backend mặc định
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được camera index {index}")
        return cap

    @staticmethod
    def picture_format(cap) -> str:
        """What the camera really sends: "MJPG", "YUY2"... or "" when unknown."""
        code = int(cap.get(cv2.CAP_PROP_FOURCC))
        text = code.to_bytes(4, "little").decode("ascii", "replace") if 0 < code < 2 ** 32 else ""
        return text if text.isalnum() else ""

    @classmethod
    def find(cls, name, fallback):
        if not name:
            return fallback
        devices = cls.names()
        for i, dev in enumerate(devices):
            if name.lower() in dev.lower():
                print(f"[INFO] Tìm thấy '{dev}' tại index {i}")
                return i
        print(f"[WARN] Không thấy camera chứa tên '{name}' trong {devices}, dùng index {fallback}")
        return fallback
