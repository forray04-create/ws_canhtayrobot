"""Tầng 2: tách nền bằng GMM tự viết (Stauffer-Grimson), rồi làm sạch bằng hình thái.

Mỗi điểm ảnh giữ K phân phối Gauss (trọng số w, trung bình mu, phương sai var).
Phân phối nào xuất hiện nhiều và ít dao động được coi là nền.
"""
import cv2
import numpy as np

# L nhân hệ số nhỏ để bóng đổ, đổi sáng ít bị coi là vật
HE_SO = np.array([0.7, 1.5, 1.5], np.float32)


class GMM:
    def __init__(self, k=3, alpha=0.005, nguong=3.0, ty_le_nen=0.8, var0=120.0, var_min=25.0):
        self.k, self.alpha, self.nguong = k, alpha, nguong
        self.ty_le_nen, self.var0, self.var_min = ty_le_nen, var0, var_min
        self.mu = None

    def _khoi_tao(self, x):
        h, w = x.shape[:2]
        self.mu = np.repeat(x[None], self.k, axis=0)                  # K x H x W x 3
        self.var = np.full((self.k, h, w), self.var0, np.float32)
        self.w = np.zeros((self.k, h, w), np.float32)
        self.w[0] = 1

    def apply(self, lab, alpha=None, dong_bang=None):
        """Trả về mask (255 = tiền cảnh). dong_bang: mask vùng KHÔNG được học vào nền."""
        x = lab.astype(np.float32) * HE_SO
        if self.mu is None:
            self._khoi_tao(x)
        alpha = self.alpha if alpha is None else alpha

        d2 = ((x[None] - self.mu) ** 2).sum(axis=3)                   # K x H x W
        khop = (d2 < self.nguong ** 2 * self.var * 3) & (self.w > 0)
        # Chọn phân phối khớp có độ ưu tiên w/sigma cao nhất
        uu_tien = self.w / np.sqrt(self.var)
        chon = np.where(khop, uu_tien, -1.0).argmax(axis=0)
        co_khop = khop.any(axis=0)

        # Phân phối nào thuộc nền: xếp theo w/sigma, lấy tới khi đủ ty_le_nen
        thu_tu = np.argsort(-uu_tien, axis=0)
        w_xep = np.take_along_axis(self.w, thu_tu, axis=0)
        la_nen_xep = (np.cumsum(w_xep, axis=0) - w_xep) < self.ty_le_nen
        la_nen = np.empty_like(la_nen_xep)
        np.put_along_axis(la_nen, thu_tu, la_nen_xep, axis=0)
        nen = co_khop & np.take_along_axis(la_nen, chon[None], axis=0)[0]

        if alpha > 0:
            hoc = np.ones(chon.shape, bool) if dong_bang is None else dong_bang == 0
            for i in range(self.k):
                m = hoc & co_khop & (chon == i)
                a = alpha * hoc
                self.w[i] += a * (m - self.w[i])
                rho = max(alpha, 0.02)
                self.mu[i][m] += rho * (x[m] - self.mu[i][m])
                self.var[i][m] += rho * (d2[i][m] / 3 - self.var[i][m])
            # Không khớp phân phối nào: thay phân phối yếu nhất bằng giá trị mới
            moi = hoc & ~co_khop
            if moi.any():
                yeu = self.w.argmin(axis=0)
                for i in range(self.k):
                    m = moi & (yeu == i)
                    self.mu[i][m], self.var[i][m], self.w[i][m] = x[m], self.var0, alpha
            np.maximum(self.var, self.var_min, out=self.var)
            self.w /= self.w.sum(axis=0, keepdims=True)

        return np.where(nen, 0, 255).astype(np.uint8)

    def hoc_nen(self, ds_lab):
        """Học nền từ một loạt khung hình băng tải TRỐNG."""
        self.mu = None
        for i, lab in enumerate(ds_lab):
            self.apply(lab, alpha=max(1.0 / (i + 1), 0.02))


def loc_loa_bong(mask, lab, gmm):
    """Bỏ khỏi mask: chỗ SÁNG HƠN nền (lóa) và chỗ tối nhẹ nhưng cùng màu nền (bóng)."""
    chinh = gmm.w.argmax(axis=0)[None, ..., None]
    nen = np.take_along_axis(gmm.mu, chinh, axis=0)[0] / HE_SO
    x = lab.astype(np.float32)
    cung_mau = np.abs(x[:, :, 1:] - nen[:, :, 1:]).max(axis=2) < 6
    loa = x[:, :, 0] > nen[:, :, 0] + 18
    bong = cung_mau & (x[:, :, 0] > 0.7 * nen[:, :, 0]) & (x[:, :, 0] <= nen[:, :, 0])
    mask = mask.copy()
    mask[loa | bong] = 0
    return mask


def tim_mat_bang(lab_nen, le=3):
    """Cột trái, phải của mặt băng tải XANH LÁ trong ảnh nền (Lab: kênh a thấp = xanh lá)."""
    xanh = (lab_nen[:, :, 1] < 118).mean(axis=0) > 0.4
    rong = len(xanh)
    cot = np.flatnonzero(xanh)
    if len(cot) < 0.25 * rong:                 # không thấy băng xanh: dùng cả vùng
        return 0, rong
    doan = np.split(cot, np.flatnonzero(np.diff(cot) > 6) + 1)
    dai_nhat = max(doan, key=len)
    return max(int(dai_nhat[0]) - le, 0), min(int(dai_nhat[-1]) + 1 + le, rong)


def lam_sach(mask):
    """Mở (xóa đốm nhỏ) rồi đóng (vá lỗ) và tô đặc từng khối."""
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k7)
    vien, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, vien, -1, 255, -1)
    return mask
