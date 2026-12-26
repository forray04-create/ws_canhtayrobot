"""Mở camera và đọc bảng hiệu chuẩn AprilGrid 6x6 (tag36h11, ID 0-35).

  python doc_bang.py                 đọc ID, vị trí từng ô mã
  python doc_bang.py --canh 30       thêm tỷ lệ mm/pixel (--canh: cạnh 1 ô mã đo bằng thước, mm)

s: lưu kết quả ra bang_doc.json + bang_doc.png | q: thoát
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
TONG = 36


class DocBang:
    """Bộ đọc bảng: self.cam = số camera, self.canh = cạnh 1 ô mã (mm) hoặc None."""

    def __init__(self, cam=1, canh=None):
        self.cam, self.canh = cam, canh
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.bo_doc = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)

    def doc(self, frame):
        """Trả về {id: 4 góc (pixel)}. Phóng to 2 lần vì ô mã khá nhỏ trên ảnh."""
        xam = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        to = cv2.resize(xam, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        goc, ids, _ = self.bo_doc.detectMarkers(to)
        if ids is None:
            return {}
        return {int(i): g[0] / 2 for g, i in zip(goc, ids.ravel()) if i < TONG}

    def chay(self):
        cap = cv2.VideoCapture(self.cam, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not cap.isOpened() or not cap.read()[0]:
            raise SystemExit(f"Không mở được camera index={self.cam}")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                the = self.doc(frame)
                view = frame.copy()
                for i, g in the.items():
                    cv2.polylines(view, [np.int32(g)], True, (0, 255, 0), 1)
                    tam = np.int32(g.mean(0))
                    cv2.circle(view, tuple(map(int, tam)), 2, (0, 0, 255), -1)
                    cv2.putText(view, str(i), (int(tam[0]) - 7, int(tam[1]) + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                dong, ket_qua = [f"Doc duoc {len(the)}/{TONG} o ma"], {"so_o": len(the)}
                if the:
                    canh_px = float(np.mean([np.linalg.norm(g - np.roll(g, 1, 0), axis=1)
                                             for g in the.values()]))
                    dong.append(f"Canh 1 o: {canh_px:.1f} px")
                    ket_qua["canh_px"] = canh_px
                    if self.canh:
                        ket_qua["mm_moi_pixel"] = self.canh / canh_px
                        dong.append(f"1 px = {self.canh / canh_px:.3f} mm")
                for k, chu in enumerate(dong):
                    cv2.putText(view, chu, (10, 30 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 0, 255), 2)
                cv2.imshow("Doc bang", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s") and the:
                    ket_qua["o_ma"] = {i: {"tam": g.mean(0).round(1).tolist(),
                                           "goc": g.round(1).tolist()} for i, g in sorted(the.items())}
                    (BASE / "bang_doc.json").write_text(json.dumps(ket_qua, indent=1))
                    cv2.imwrite(str(BASE / "bang_doc.png"), view)
                    print(f"Đã lưu {len(the)} ô mã vào bang_doc.json và bang_doc.png")
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--canh", type=float, help="cạnh 1 ô mã (mm)")
    args = ap.parse_args()
    DocBang(args.cam, args.canh).chay()
