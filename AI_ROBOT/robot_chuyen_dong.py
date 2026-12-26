"""Robot: GỐC, ĐẦU, đang HOẠT ĐỘNG hay ĐỨNG YÊN — chỉ dùng đặc trưng học bởi U-Net.

Không dùng ngưỡng màu. Hai mạng U-Net tự xây:
  - robot_dau.MangDau     : bản đồ xác suất "đây là đầu robot" -> vị trí ĐẦU
  - MangTach (Write 2)    : phân lớp từng điểm ảnh trên băng: nền / vật / viền / ROBOT
Gốc = tâm khung đế bạn kéo một lần (đế không di chuyển). Bấm g để chọn lại.
Đang hoạt động = vị trí ĐẦU dời đi trong 0.4 giây gần nhất.

Chạy riêng:       python robot_chuyen_dong.py            (g: chọn lại đế, q: thoát)
Chạy cùng băng tải: python "Write 4_nhan_dien.py"
"""
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import robot_dau

DATA = Path(__file__).resolve().parent / "dataset" / "train_data" / "robot"
FILE_VUNG = DATA / "vung_robot.json"
FILE_DE = DATA / "de_robot.json"       # khung quanh đế (phần không di chuyển)

TRE = 0.4            # so vị trí đầu với lúc cách đây bao nhiêu giây
DAU_DI = 12          # đầu dời hơn 12 px trong TRE giây -> đang hoạt động
GIU = 0.8            # giữ trạng thái hoạt động thêm (giây) khi robot khựng lại
BAN_KINH_DAU = 35    # khung vật cách điểm ĐẦU dưới 35 px -> là đầu kẹp, bỏ qua
TI_LE_ROBOT = 0.3    # khung vật có hơn 30% điểm ảnh mạng xếp lớp ROBOT -> bỏ qua


def chon_de(robot, frame):
    """Người dùng kéo khung quanh đế robot; lưu lại cho lần sau."""
    ten = "Keo khung quanh DE robot (phan khong di chuyen) roi ENTER"
    r = cv2.selectROI(ten, frame, showCrosshair=True)
    cv2.destroyWindow(ten)
    if r[2] and r[3]:
        robot.de = [int(v) for v in r]
        FILE_DE.parent.mkdir(parents=True, exist_ok=True)
        FILE_DE.write_text(json.dumps(robot.de))


class TheoDoiRobot:
    def __init__(self, vung, de=None):
        self.vung = vung                # (x, y, w, h) vùng robot trên khung hình
        self.de = de                    # (x, y, w, h) đế, theo khung hình đầy đủ
        self.mang = robot_dau.nap()     # U-Net tìm đầu, None nếu chưa train
        self.dau = None                 # (x, y) đầu kẹp trên khung hình
        self.tin = 0.0                  # độ tin cậy của điểm đầu
        self.ls_dau = deque()           # (thời gian, điểm đầu)
        self.lan_cuoi = -1e9
        self.dang_chay = False
        self.robot_bang = None          # mặt nạ lớp ROBOT trên băng (khung hình đầy đủ)
        self.hc = None                  # dữ liệu hiệu chuẩn pixel -> mm (nạp khi cần)

    @property
    def tam(self):
        """Gốc robot: tâm khung đế."""
        if not self.de:
            return None
        x, y, w, h = self.de
        return x + w // 2, y + h // 2

    def cap_nhat(self, frame, bang=None, t=None):
        """Tìm đầu bằng U-Net, xét hoạt động. bang: vùng băng tải để mạng nhìn cả đầu kẹp thò vào."""
        t = time.time() if t is None else t
        if self.mang is None:
            return False
        x, y, w, h = self.vung
        x0, x1 = x, x + w
        if bang:
            x0, x1 = min(x0, bang[0]), max(x1, bang[0] + bang[2])
        (px, py), self.tin = robot_dau.tim_dau(self.mang, frame[y:y + h, x0:x1])
        self.dau = (int(x0 + px), int(y + py)) if self.tin >= robot_dau.TIN_CAY else None

        if self.dau:
            self.ls_dau.append((t, self.dau))
        while self.ls_dau and t - self.ls_dau[0][0] > TRE:
            self.ls_dau.popleft()
        if self.dau and self.ls_dau and np.hypot(*np.subtract(self.dau, self.ls_dau[0][1])) > DAU_DI:
            self.lan_cuoi = t
        self.dang_chay = t - self.lan_cuoi <= GIU
        return self.dang_chay

    def dat_robot_bang(self, lop, vung_bang, co_khung):
        """lop: bản đồ lớp U-Net của vùng băng (cỡ lúc train). Lưu phần lớp 3 = robot."""
        x, y, w, h = vung_bang
        self.robot_bang = np.zeros(co_khung, np.uint8)
        m = (lop == 3).astype(np.uint8)
        if m.any():
            self.robot_bang[y:y + h, x:x + w] = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

    def la_tay(self, goc4):
        """Phát hiện trên băng (4 góc, toạ độ khung hình) có phải là robot không."""
        goc4 = np.float32(goc4).reshape(-1, 1, 2)
        if self.dau is not None and cv2.pointPolygonTest(goc4, self.dau, True) > -BAN_KINH_DAU:
            return True                 # sát điểm ĐẦU do U-Net tìm
        if self.robot_bang is None or not self.robot_bang.any():
            return False
        o = np.zeros_like(self.robot_bang)
        cv2.fillConvexPoly(o, np.int32(goc4.reshape(-1, 2)), 1)
        dt = int(o.sum())
        return dt > 0 and int((o & self.robot_bang).sum()) > TI_LE_ROBOT * dt


def so_voi_goc(robot, diem):
    """Toạ độ của điểm (khung hình) lấy GỐC robot làm (0, 0). x: sang phải, y: xuống dưới.
    Có hieu_chuan.json (chạy: python hieu_chuan.py mm) thì trả mm, chưa có thì trả pixel."""
    if robot is None or robot.tam is None or diem is None:
        return None
    if robot.hc is None:
        hc_file = Path(__file__).resolve().parent / "hieu_chuan.json"
        robot.hc = json.loads(hc_file.read_text()) if hc_file.exists() else {}
    if "H" in robot.hc:
        import hieu_chuan
        gx, gy = hieu_chuan.pixel_sang_mm(*robot.tam, robot.hc)
        px, py = hieu_chuan.pixel_sang_mm(*diem, robot.hc)
        return px - gx, py - gy, "mm"
    return diem[0] - robot.tam[0], diem[1] - robot.tam[1], "px"


def nap():
    """Trả bộ theo dõi, hoặc None nếu chưa chọn vùng robot."""
    if not FILE_VUNG.exists():
        return None
    de = json.loads(FILE_DE.read_text()) if FILE_DE.exists() else None
    return TheoDoiRobot(json.loads(FILE_VUNG.read_text()), de)


def ve(view, robot):
    """Vẽ kết quả của lần cap_nhat gần nhất."""
    x, y, w, h = robot.vung
    mau = (255, 0, 255) if robot.dang_chay else (160, 160, 160)
    cv2.rectangle(view, (x, y), (x + w, y + h), mau, 1)
    chu = "ROBOT: CHUA TRAIN MANG DAU" if robot.mang is None else \
        ("ROBOT: DANG HOAT DONG" if robot.dang_chay else "ROBOT: DUNG YEN")
    cv2.putText(view, chu, (x + 8, y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, mau, 2)
    if robot.robot_bang is not None and robot.robot_bang.any():   # tô tím phần robot trên băng
        m = robot.robot_bang > 0
        view[m] = (0.5 * view[m] + (127, 0, 127)).astype(np.uint8)
    if robot.tam:
        cv2.drawMarker(view, robot.tam, (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(view, "GOC", (robot.tam[0] + 8, robot.tam[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if robot.dau:
            cv2.line(view, robot.tam, robot.dau, (0, 255, 255), 2)
    if robot.dau:
        cv2.circle(view, robot.dau, 6, (0, 255, 255), -1)
        cv2.putText(view, f"DAU ({robot.dau[0]},{robot.dau[1]}) {robot.tin:.0%}",
                    (robot.dau[0] + 8, robot.dau[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


def main():
    robot = nap()
    if robot is None:
        raise SystemExit('Chưa có vùng robot. Chạy "Write 1_thu_thap.py" để chọn vùng.')
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Không đọc được camera index=1.")
                break
            if robot.de is None:
                chon_de(robot, frame)
            robot.cap_nhat(frame)
            view = frame.copy()
            ve(view, robot)
            cv2.imshow("Robot", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("g"):
                chon_de(robot, frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
