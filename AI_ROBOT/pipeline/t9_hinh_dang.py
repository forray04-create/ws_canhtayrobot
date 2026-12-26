"""Khung xoay ôm sát vật: đo khi nhìn rõ, đủ số lần thì KHÓA lại."""
import cv2
import numpy as np

VUNG_DO = (0.0, 0.6)   # chỉ đo trong khoảng này của băng tải (tỷ lệ chiều cao, tính từ trên)
SO_LAN_DO = 10         # đủ số lần đo sạch thì khóa


def do_khung_xoay(mask, tam, wh):
    """Tìm khối chứa tâm vật. Trả về (cạnh dài, cạnh ngắn, góc độ) hoặc None."""
    vien, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in vien:
        if cv2.pointPolygonTest(c, (float(tam[0]), float(tam[1])), False) < 0:
            continue
        _, _, w, h = cv2.boundingRect(c)
        if not 0.7 < w * h / max(wh[0] * wh[1], 1) < 1.4:   # dính tay / bị che: bỏ
            return None
        _, (a, b), goc = cv2.minAreaRect(c)
        if a < b:
            a, b, goc = b, a, goc + 90
        return a, b, goc % 180
    return None


class HinhDang:
    def __init__(self):
        self.ds, self.khoa = [], False

    def them(self, do):
        if do is None or self.khoa:
            return
        self.ds.append(do)
        self.khoa = len(self.ds) >= SO_LAN_DO

    @property
    def gia_tri(self):
        """(dài, ngắn, góc): trung vị kích thước, trung bình vòng của góc."""
        if not self.ds:
            return None
        d = np.array(self.ds)
        rad = np.radians(d[:, 2] * 2)               # góc 0 và 180 là một
        goc = np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) / 2
        return float(np.median(d[:, 0])), float(np.median(d[:, 1])), float(goc % 180)

    def bon_goc(self, tam):
        """4 đỉnh khung xoay đặt tại tâm hiện tại."""
        dai, ngan, goc = self.gia_tri
        return cv2.boxPoints(((float(tam[0]), float(tam[1])), (dai, ngan), goc)).astype(np.int32)
