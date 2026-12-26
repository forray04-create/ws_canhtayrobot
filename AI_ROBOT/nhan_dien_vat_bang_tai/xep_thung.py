"""Thùng giả lập trên bàn + vùng gắp trên băng tải + gợi ý vị trí xếp vật tối ưu (3D, nhiều tầng).

Thuật toán theo hướng bài báo PCT (Zhao et al., "Deliberate Planning of 3D Bin Packing on Packing
Configuration Trees", arXiv 2504.04421), bản KHÔNG cần huấn luyện:
- Cây cấu hình: mỗi hộp đã đặt là một nút trong (x, y, z, kích thước); các VỊ TRÍ ỨNG VIÊN (nút lá)
  sinh theo kiểu Event Point: x lấy từ {0, mép trái, mép phải các hộp}, y tương tự, 2 hướng xoay
  (0 / 90 độ, đầu hút đặt từ trên xuống). Thả vật từ trên xuống -> z = đỉnh cao nhất bên dưới.
- Ràng buộc: nằm trong thùng, không chồng lấn, khe KHE mm, z + cao <= CAO_THUNG,
  ỔN ĐỊNH: vật ở tầng trên phải được đỡ >= MIN_DO diện tích đáy.
- Chấm điểm nhanh (giống DBL - "sâu nhất, sát góc"): tầng thấp trước, khối gọn nhất, sát góc trên-trái.
- Lập kế hoạch (giống ToP): lấy vài ứng viên tốt nhất, với mỗi ứng viên MÔ PHỎNG THỬ (rollout)
  xếp các hộp CÒN LẠI trong kho theo nhiều thứ tự ngẫu nhiên; chọn ứng viên mà trung bình xếp được
  nhiều thể tích nhất. Kế hoạch được tính trước ở luồng nền ngay khi thùng thay đổi (giống
  "asynchronous pipeline" của bài báo) nên khi vật tới vùng gắp đã có sẵn vị trí.
- BÁO ĐẦY: khi không còn vị trí 3D hợp lệ nào cho các hộp còn lại trong kho.

- Thùng: khoanh vị trí thùng trên bàn (phím t). Kích thước thật cố định KICH_THUNG = 100 x 100 mm,
  cao CAO_THUNG = 10 mm. Vùng gắp: khoanh trên băng tải (phím p).
- Vật trong vùng gắp: đo dài x rộng, nhận loại hộp theo LOAI_HOP (lệch <= 8 mm mỗi chiều -> gán
  thẳng kích thước chuẩn), tìm vị trí tối ưu.
- MẤT NHẬN DIỆN: vật đang có gợi ý mà biến mất -> vẫn GIỮ vị trí tối ưu trên màn hình; biến mất hơn
  MAT_GIAY giây (đã bị lấy ra) -> ghi vật ĐÚNG vào vị trí tối ưu đã hiển thị. Nếu vật xuất hiện lại
  (cùng id, hoặc id mới cùng loại ở gần) thì nối lại / tự hoàn tác. Vật chạy ra khỏi vùng gắp: bỏ.
- d: ghi tay | u: bỏ vật vừa ghi | c: xóa hết | l: in danh sách. Dữ liệu lưu trong xep_thung.json.
"""
import json
import math
import os
import threading
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

import hieu_chuan

FILE = Path(__file__).resolve().parent / "xep_thung.json"
FILE_LIVE = Path(__file__).resolve().parent / "xep_thung_live.json"   # gợi ý hiện tại, cho mô phỏng 3D
KICH_THUNG = (100.0, 100.0)   # mm, dài x rộng lòng thùng
CAO_THUNG = 10.0              # mm

# Danh mục hộp thật: tên -> (dài, rộng, cao, số lượng), đơn vị mm
LOAI_HOP = {
    "A": (40, 40, 2, 2),
    "B": (60, 40, 2, 2),
    "C": (40, 25, 2, 2),
    "D": (25, 25, 2, 3),
    "E": (90, 25, 2, 1),
    "F": (10, 10, 2, 1),
}
SAI_CHO_PHEP = 8.0  # mm: mỗi chiều đo lệch tối đa bấy nhiêu so với hộp thật thì vẫn nhận là loại đó
KHE = 2             # mm khe hở giữa các vật (và 1 mm với thành thùng); số nguyên vì bản đồ độ cao 1 mm/ô
XEP_CHONG = True    # True: được xếp chồng nhiều tầng | False: chỉ xếp tầng đáy (như bản cũ)
MIN_DO = 0.8        # vật tầng trên phải được đỡ >= 80% diện tích đáy
SO_UNG_VIEN = 8     # số ứng viên tốt nhất đưa vào mô phỏng thử (+ ứng viên tốt nhất của mỗi tầng khác)
SO_LAN_THU = 24     # số lần mô phỏng thử cho mỗi ứng viên
TRONG_SO_DAY = 3.0  # điểm thưởng mỗi mm2 đáy được phủ khi mô phỏng thử (0 = chỉ tính thể tích xếp được)
                    # thử 30 thứ tự: 0 -> phủ đáy TB 76%, 3 -> 81% (vẫn xếp đủ 11 hộp 29/30 lần)
SO_MAU_KT = 15      # lấy trung vị kích thước vật qua 15 khung cho ổn định
MAT_GIAY = 1.5      # vật trong vùng gắp biến mất lâu hơn chừng này giây -> coi là đã lấy ra đặt vào thùng
HOAN_TAC_GIAY = 3.0  # vật vừa tự ghi mà xuất hiện lại trong chừng này giây -> ghi nhầm (mất dấu), tự hoàn tác
GAN_PX = 40         # "xuất hiện lại gần chỗ cũ" = cách vị trí cuối dưới 40 px
TOI_DA_O = 300      # số ô chia tối đa
EPS = 1e-6


def khop_loai(dai, rong):
    """Kích thước đo được (mm) -> tên loại hộp gần nhất, hoặc None nếu không giống loại nào."""
    a, b = max(dai, rong), min(dai, rong)
    tot, lech_tot = None, None
    for ten, (d, r, _, _) in LOAI_HOP.items():
        ld, lr = abs(a - max(d, r)), abs(b - min(d, r))
        if ld <= SAI_CHO_PHEP and lr <= SAI_CHO_PHEP and (lech_tot is None or ld + lr < lech_tot):
            tot, lech_tot = ten, ld + lr
    return tot


def ghi_file(path, noi_dung):
    """Ghi file kiểu nguyên khối (ghi file tạm rồi thay), để chương trình khác không đọc phải file dở."""
    tam = path.with_suffix(".tmp")
    tam.write_text(noi_dung, encoding="utf-8")
    for _ in range(5):
        try:
            os.replace(tam, path)
            return
        except PermissionError:          # Windows: file đang bị chương trình khác mở đọc
            time.sleep(0.02)


def _goc4(rect):
    x, y, w, h = rect
    return np.float32([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


# ====================== cây cấu hình xếp (PCT) dạng bản đồ độ cao ======================
class BanDo:
    """Trạng thái thùng: các hộp đã đặt (nút trong) + bản đồ độ cao 1 mm/ô để sinh nút lá nhanh.
    Mỗi hộp o = (x, y, w, h, z, dz) mm; w, h đã cộng khe KHE."""

    def __init__(self, ds, kich=KICH_THUNG, cao=CAO_THUNG):
        self.L, self.W, self.H = int(round(kich[0])), int(round(kich[1])), float(cao)
        self.hm = np.zeros((self.W, self.L), np.float32)
        self.xs, self.ys = {0}, {0}
        self.phai = self.duoi = 0
        self._tp = None
        for o in ds:
            self.dat(o)

    def dat(self, o):
        x, y, w, h, z, dz = o
        x, y, w, h = int(x), int(y), int(w), int(h)
        self.hm[y:y + h, x:x + w] = z + dz
        self.xs.update((x, x + w))
        self.ys.update((y, y + h))
        self.phai, self.duoi = max(self.phai, x + w), max(self.duoi, y + h)
        self._tp = None

    def _tich_phan(self):
        """Ảnh tích phân của (độ cao >= v) cho từng mức độ cao v -> đếm ô trong 1 hình chữ nhật O(1)."""
        if self._tp is None:
            muc = np.unique(self.hm)
            self._tp = []
            for v in muc[muc > 0][::-1]:                  # từ cao xuống thấp
                I = np.zeros((self.W + 1, self.L + 1), np.int32)
                I[1:, 1:] = (self.hm >= v - EPS).cumsum(0).cumsum(1)
                self._tp.append((float(v), I))
        return self._tp

    def ung_vien(self, dai, rong, dz, chong=None, chi_tot=False):
        """Mọi vị trí hợp lệ (nút lá) cho hộp dai x rong x dz, sắp theo điểm (nhỏ = tốt).
        Trả list (diem, (x, y, w, h, z, dz), ti_le_do); chi_tot=True -> chỉ phần tử tốt nhất hoặc None."""
        chong = XEP_CHONG if chong is None else chong
        tp = self._tich_phan()
        X, Y = np.meshgrid(np.fromiter(self.xs, int), np.fromiter(self.ys, int))
        X, Y = X.ravel(), Y.ravel()
        kq = []
        for w, h in {(int(dai) + KHE, int(rong) + KHE), (int(rong) + KHE, int(dai) + KHE)}:
            ok = (X + w <= self.L) & (Y + h <= self.W)
            x, y = X[ok], Y[ok]
            if not len(x):
                continue
            z = np.zeros(len(x))
            do = np.ones(len(x))
            chua = np.ones(len(x), bool)
            for v, I in tp:                                # mức cao nhất có ô trong hình = z khi thả xuống
                c = I[y + h, x + w] - I[y, x + w] - I[y + h, x] + I[y, x]
                moi = chua & (c > 0)
                z[moi], do[moi] = v, c[moi] / (w * h)
                chua &= ~moi
            hop = (z + dz <= self.H + EPS) & ((z <= EPS) | (do >= MIN_DO))
            if not chong:
                hop &= z <= EPS
            if not hop.any():
                continue
            x, y, z, do = x[hop], y[hop], z[hop], do[hop]
            dien = np.maximum(x + w, self.phai) * np.maximum(y + h, self.duoi)   # khung bao khối đã xếp
            diem = z * 1e7 + dien * 10.0 + (y * self.L + x) * 1e-3
            kq += [(d, (int(a), int(b), w, h, float(c), float(dz)), float(e))
                   for d, a, b, c, e in zip(diem, x, y, z, do)]
        if chi_tot:
            return min(kq, key=lambda t: t[0]) if kq else None
        kq.sort(key=lambda t: t[0])
        return kq


def _the_tich(hop):
    return hop[0] * hop[1] * hop[2]


def lap_ke_hoach(ds, dai, rong, dz, con_hop, kich=KICH_THUNG, cao=CAO_THUNG):
    """Chọn vị trí tối ưu cho hộp dai x rong x dz.
    con_hop: [(dài, rộng, cao)] các hộp còn lại trong kho (chưa biết thứ tự sẽ tới).
    Trả (o, thong_tin) hoặc (None, None) nếu không còn chỗ."""
    bd = BanDo(ds, kich, cao)
    uv = bd.ung_vien(dai, rong, dz)
    if not uv:
        return None, None
    chon, tang_da = uv[:SO_UNG_VIEN], {c[1][4] for c in uv[:SO_UNG_VIEN]}
    for c in uv[SO_UNG_VIEN:]:                        # thêm ứng viên tốt nhất của mỗi tầng khác (xếp chồng)
        if c[1][4] not in tang_da:
            chon.append(c)
            tang_da.add(c[1][4])
    if len(chon) == 1 or not con_hop:
        return chon[0][1], {"ung_vien": len(uv), "thu": 0, "kv_mm3": None}
    # cùng một bộ thứ tự ngẫu nhiên cho mọi ứng viên -> so sánh công bằng; hạt giống cố định -> lặp lại được
    rng = np.random.default_rng(zlib.crc32(repr((sorted(ds), dai, rong, sorted(con_hop))).encode()))
    thu_tu = [rng.permutation(len(con_hop)) for _ in range(SO_LAN_THU)]
    tot, gt_tot = None, None
    for k, (diem, o, _) in enumerate(chon):
        tong = 0.0
        for tt in thu_tu:
            b = BanDo(ds, kich, cao)
            b.dat(o)
            for j in tt:
                p = b.ung_vien(*con_hop[j], chi_tot=True)
                if p is not None:
                    b.dat(p[1])
                    tong += _the_tich(con_hop[j])
            tong += TRONG_SO_DAY * np.count_nonzero(b.hm)          # thưởng thêm cho phần đáy được phủ
        gt = (tong / len(thu_tu), -k)                 # hòa -> ứng viên có điểm nhanh tốt hơn
        if gt_tot is None or gt > gt_tot:
            tot, gt_tot = o, gt
    return tot, {"ung_vien": len(uv), "thu": len(chon) * len(thu_tu),
                 "kv_mm3": round(gt_tot[0] + dai * rong * dz, 1)}


# ====================== thùng trên ảnh camera ======================
class XepThung:
    def __init__(self, hc):
        self.hc = hc
        self.thung_px = self.gap_px = None
        self.nhat_ky = []           # thông tin từng vật đã đặt; v["o"] = (x, y, w, h, z, dz) mm
        self.kich = None            # (dài, rộng) mm của thùng
        self.kich_do = None         # kích thước khoanh trên ảnh đo được (để kiểm tra hiệu chuẩn)
        self.M = None               # mm trong thùng -> pixel
        self._kt = {}               # id vật -> các lần đo kích thước gần nhất
        self._kh = {}               # kế hoạch đã tính: khóa -> (o_list, thong_tin)
        self._khoa_lock = threading.Lock()
        self._nen = None            # luồng nền tính trước kế hoạch
        self._cache_day = (None, False)
        self.vat = None             # (id, dài, rộng, loại, dài đo, rộng đo) vật đang ở vùng gắp
        self.o = []                 # các ô cho vật đang gắp, o[0] = tối ưu
        self.tt_kh = None           # thông tin kế hoạch của o[0]
        self.mat_nd = 0.0           # > 0: vật đang gắp bị mất nhận diện được bấy nhiêu giây
        self.cho = None             # vật đang chờ bị lấy ra: {"id", "vat", "o", "khoa", "luc_thay", "p"}
        self.da_ghi = set()         # id vật đã ghi (không ghi lại lần 2)
        self.vua_ghi = []           # các lần tự ghi gần đây, chờ xem vật có xuất hiện lại không
        self.thong_bao = ("", 0.0)
        self._da_bao_day = False
        if FILE.exists():
            d = json.loads(FILE.read_text(encoding="utf-8"))
            self.gap_px = d.get("gap_px")
            if d.get("thung_px"):
                self.dat_thung(d["thung_px"], giu_vat=True)
                self.nhat_ky = [self._chuan_hoa(v) for v in d.get("vat_trong_thung", []) if "o" in v]
        self._da_bao_day = self.day()
        self._tinh_truoc()

    @staticmethod
    def _chuan_hoa(v):
        """Dữ liệu bản cũ (2D, o có 4 số) -> 3D tầng đáy."""
        if len(v["o"]) == 4:
            v["o"] = [*v["o"], 0.0, float(v.get("cao_mm") or 2.0)]
            v.setdefault("z_mm", 0.0)
            v.setdefault("tang", 1)
        return v

    @property
    def da_xep(self):
        return [tuple(v["o"]) for v in self.nhat_ky]

    def _khoa(self):
        return tuple(self.da_xep)

    # ---------- đơn vị ----------
    @property
    def dv(self):
        return "mm" if self.hc and "H" in self.hc else "px"

    def _mm(self, p):
        if self.dv == "mm":
            return np.array(hieu_chuan.pixel_sang_mm(float(p[0]), float(p[1]), self.hc))
        return np.array(p, float)

    def _px(self, pts_mm):
        return cv2.perspectiveTransform(np.float32(pts_mm).reshape(-1, 1, 2), self.M).reshape(-1, 2)

    # ---------- khai báo vùng, lưu ----------
    def luu(self):
        ghi_file(FILE, json.dumps({"thung_px": self.thung_px, "gap_px": self.gap_px,
                                   "kich_thung": self.kich, "cao_thung": CAO_THUNG, "xep_chong": XEP_CHONG,
                                   "day": self.day(), "lap_day_phan_tram": round(self.lap_day(), 1),
                                   "the_tich_phan_tram": round(self.the_tich(), 1),
                                   "vat_trong_thung": self.nhat_ky}, indent=1, ensure_ascii=False))

    def xuat_live(self):
        """Ghi gợi ý hiện tại (vật đang gắp + vị trí tối ưu) cho mô phỏng 3D; chỉ ghi khi có thay đổi."""
        goi_y = None
        if self.vat is not None and self.o:
            i, dai, rong, loai, _, _ = self.vat
            x, y, w, h, z, dz = self.o[0]
            goi_y = {"id_vat": int(i), "loai": loai, "x_mm": x + KHE / 2, "y_mm": y + KHE / 2, "z_mm": z,
                     "rong_dat_mm": w - KHE, "cao_dat_mm": h - KHE, "cao_mm": dz,
                     "tang": self._tang(z), "con_cho": len(self.o), "mat_nhan_dien": self.mat_nd > 0}
        trang_thai = {"goi_y": goi_y, "khong_con_cho": self.vat is not None and not self.o}
        if trang_thai != getattr(self, "_live_cu", None):
            self._live_cu = trang_thai
            ghi_file(FILE_LIVE, json.dumps(trang_thai, ensure_ascii=False))

    def dat_thung(self, rect, giu_vat=False):
        """rect = (x, y, w, h) pixel khoanh quanh lòng thùng trên bàn."""
        self.thung_px = [int(v) for v in rect]
        g = _goc4(self.thung_px)
        m = [self._mm(p) for p in g]
        self.kich_do = (float((np.linalg.norm(m[1] - m[0]) + np.linalg.norm(m[2] - m[3])) / 2),
                        float((np.linalg.norm(m[3] - m[0]) + np.linalg.norm(m[2] - m[1])) / 2))
        self.kich = KICH_THUNG
        L, W = self.kich
        self.M = cv2.getPerspectiveTransform(np.float32([(0, 0), (L, 0), (L, W), (0, W)]), g)
        self._cache_day = (None, False)
        if not giu_vat:                      # khoanh thùng mới -> thùng rỗng (lúc nạp file thì không ghi đè)
            self.nhat_ky, self._da_bao_day, self.cho = [], False, None
            self.luu()
            self._tinh_truoc()

    def dat_gap(self, rect):
        self.gap_px = [int(v) for v in rect]
        self.luu()

    # ---------- kế hoạch xếp ----------
    @staticmethod
    def _tang(z):
        return int(round(z / 2.0)) + 1 if z else 1

    def con_lai(self):
        """{loại: số hộp còn chưa xếp}."""
        da = [v["loai"] for v in self.nhat_ky]
        return {t: v[3] - da.count(t) for t, v in LOAI_HOP.items()}

    def _hop_con(self, bo_loai=None):
        """Danh sách (dài, rộng, cao) các hộp còn trong kho; bớt 1 hộp loại bo_loai (vật đang gắp)."""
        con = self.con_lai()
        if bo_loai and con.get(bo_loai, 0) > 0:
            con[bo_loai] -= 1
        return [LOAI_HOP[t][:3] for t, n in con.items() for _ in range(max(n, 0))]

    def _khoa_kh(self, dai, rong, dz, loai):
        return (self._khoa(), tuple(sorted((int(dai), int(rong)))), float(dz), loai)

    def _tinh(self, ds, dai, rong, dz, loai, con_hop):
        """Kế hoạch đầy đủ: o[0] = tối ưu (có mô phỏng thử), sau đó xếp tiếp cùng cỡ để biết còn mấy chỗ."""
        o0, tt = lap_ke_hoach(list(ds), dai, rong, dz, con_hop, self.kich)
        if o0 is None:
            return [], None
        o, bd = [o0], BanDo(ds, self.kich)
        bd.dat(o0)
        while len(o) < TOI_DA_O:
            p = bd.ung_vien(dai, rong, dz, chi_tot=True)
            if p is None:
                break
            o.append(p[1])
            bd.dat(p[1])
        return o, tt

    def ke_hoach(self, dai, rong, dz, loai):
        if self.kich is None:
            return [], None
        k = self._khoa_kh(dai, rong, dz, loai)
        with self._khoa_lock:
            if k in self._kh:
                return self._kh[k]
        kq = self._tinh(self._khoa(), dai, rong, dz, loai, self._hop_con(loai))
        with self._khoa_lock:
            self._kh[k] = kq
        return kq

    def _tinh_truoc(self):
        """Luồng nền: tính sẵn kế hoạch cho mọi loại hộp còn trong kho (giống tính trước khi robot rảnh)."""
        if self.kich is None:
            return
        khoa = self._khoa()
        with self._khoa_lock:                         # bỏ kế hoạch của các trạng thái cũ
            self._kh = {k: v for k, v in self._kh.items() if k[0] == khoa}
        viec = [(t, *LOAI_HOP[t][:3]) for t, n in self.con_lai().items() if n > 0]
        hop_con = {t: self._hop_con(t) for t, *_ in viec}

        def chay():
            for t, d, r, dz in viec:
                if self._khoa() != khoa:              # thùng đã đổi -> dừng, lượt mới sẽ tính lại
                    return
                k = (khoa, tuple(sorted((d, r))), float(dz), t)
                with self._khoa_lock:
                    if k in self._kh:
                        continue
                kq = self._tinh(khoa, d, r, dz, t, hop_con[t])
                with self._khoa_lock:
                    self._kh[k] = kq
        self._nen = threading.Thread(target=chay, daemon=True)
        self._nen.start()

    def day(self):
        """True khi không còn vị trí 3D hợp lệ cho loại hộp nào trong danh mục,
        hoặc các hộp CÒN LẠI (chưa xếp) đều không vừa chỗ trống."""
        if self.kich is None:
            return False
        khoa = self._khoa()
        if self._cache_day[0] != khoa:
            bd = BanDo(khoa, self.kich)
            con = self.con_lai()
            vua = {t for t, (d, r, c, _) in LOAI_HOP.items() if bd.ung_vien(d, r, c, chi_tot=True)}
            con_hop = any(n > 0 for n in con.values())
            day = not vua or (con_hop and not any(con[t] > 0 for t in vua))
            self._cache_day = (khoa, day)
        return self._cache_day[1]

    def het_hop(self):
        return all(n <= 0 for n in self.con_lai().values())

    # ---------- ghi nhớ vật đã đặt ----------
    def _ghi(self, vat, cach, o=None, khoa=None):
        """Ghi vật vào thùng. o = vị trí tối ưu đã hiển thị (dùng đúng chỗ đó nếu thùng chưa đổi),
        không có thì tính lại. Trả True nếu ghi được."""
        i, dai, rong, loai, do_dai, do_rong = vat
        dz = float(LOAI_HOP[loai][2]) if loai else 2.0
        if o is None or khoa != self._khoa():
            ds = self.ke_hoach(dai, rong, dz, loai)[0]
            o = ds[0] if ds else None
        if o is None:
            self.thong_bao = (f"Vat #{i} KHONG CON CHO - khong ghi", time.time())
            print(f"Vật #{i} ({loai or 'lạ'}) không còn chỗ trong thùng -> không ghi.")
            return False
        x, y, w, h, z, dz = o
        xoay = abs((w - KHE) - dai) > 0.5
        self.nhat_ky.append({
            "stt": len(self.nhat_ky) + 1, "id_vat": int(i), "loai": loai,
            "dai_mm": float(dai), "rong_mm": float(rong), "cao_mm": dz,
            "do_duoc_mm": [round(do_dai, 1), round(do_rong, 1)],
            "x_mm": round(x + KHE / 2, 1), "y_mm": round(y + KHE / 2, 1),     # góc trên-trái trong thùng
            "z_mm": round(z, 1), "tang": self._tang(z),                       # đáy hộp cao bao nhiêu, tầng mấy
            "rong_dat_mm": round(w - KHE, 1), "cao_dat_mm": round(h - KHE, 1),  # cỡ chiếm chỗ theo x, y
            "xoay_90": bool(xoay), "cach_ghi": cach, "luc": time.strftime("%Y-%m-%d %H:%M:%S"),
            "o": [float(t) for t in o]})
        self.da_ghi.add(i)
        self.luu()
        self._tinh_truoc()
        v = self.nhat_ky[-1]
        self.thong_bao = (f"Da ghi #{v['stt']}: hop {loai or '?'} tai ({v['x_mm']:.0f}, {v['y_mm']:.0f}) mm "
                          f"tang {v['tang']}" + (" xoay 90" if xoay else ""), time.time())
        print(f"[{cach}] Vật #{i} hộp {loai or 'lạ'} {dai}x{rong} mm -> đặt tại "
              f"({v['x_mm']}, {v['y_mm']}) mm, tầng {v['tang']} (z={v['z_mm']} mm)"
              f"{' (xoay 90°)' if xoay else ''} | đáy {self.lap_day():.0f}% | thể tích {self.the_tich():.0f}%")
        if self.day() and not self._da_bao_day:
            self._da_bao_day = True
            con = {t: n for t, n in self.con_lai().items() if n > 0}
            print("=" * 60 + "\nTHÙNG ĐẦY: không còn chỗ 3D hợp lệ"
                  + (f" (các hộp còn lại {con} đều không vừa)." if con else "."))
            self.in_danh_sach()
        return True

    def in_danh_sach(self):
        print(f"Thùng {self.kich[0]:.0f}x{self.kich[1]:.0f}x{CAO_THUNG:.0f} mm - {len(self.nhat_ky)} vật, "
              f"đáy {self.lap_day():.1f}%, thể tích {self.the_tich():.1f}%{' - ĐẦY' if self.day() else ''}")
        for v in self.nhat_ky:
            print(f"  {v['stt']:>2}. hộp {v['loai'] or 'lạ'} {v['dai_mm']:.0f}x{v['rong_mm']:.0f} mm "
                  f"(đo {v['do_duoc_mm'][0]}x{v['do_duoc_mm'][1]}) tại x={v['x_mm']}, y={v['y_mm']} mm, "
                  f"tầng {v.get('tang', 1)}{' xoay 90°' if v['xoay_90'] else ''}  [{v['cach_ghi']}, {v['luc']}]")

    # ---------- mỗi khung hình ----------
    def _vat_tu_so_do(self, i):
        do_dai, do_rong = np.median(self._kt[i], axis=0)
        loai = khop_loai(do_dai, do_rong) if self.dv == "mm" else None
        if loai:                                         # gán thẳng kích thước hộp thật
            d, r = LOAI_HOP[loai][:2]
            dai, rong = (max(d, r), min(d, r)) if do_dai >= do_rong else (min(d, r), max(d, r))
        else:                                            # không giống loại nào: dùng số đo
            dai, rong = math.ceil(do_dai), math.ceil(do_rong)
        return (i, dai, rong, loai, float(do_dai), float(do_rong))

    def cap_nhat(self, vat_full):
        """vat_full: [(id, (x, y) pixel, (dài, rộng, đơn vị))] các vật đang thấy trên băng tải."""
        self.vat, self.o, self.tt_kh, self.mat_nd = None, [], None, 0.0
        if self.kich is None or self.gap_px is None:
            return
        gx, gy, gw, gh = self.gap_px

        def trong_vung(p):
            return gx <= p[0] <= gx + gw and gy <= p[1] <= gy + gh

        bay_gio = time.time()
        vi_tri = {i: p for i, p, _ in vat_full}
        loai_thay = {i: (khop_loai(*kt[:2]) if kt and self.dv == "mm" else None) for i, _, kt in vat_full}
        # 0) vừa tự ghi mà vật xuất hiện lại -> do mất dấu chứ không phải lấy ra -> hoàn tác
        for g in list(self.vua_ghi):
            if bay_gio - g["luc"] > HOAN_TAC_GIAY:
                self.vua_ghi.remove(g)
                continue
            lai = g["id"] in vi_tri or any(
                np.hypot(p[0] - g["p"][0], p[1] - g["p"][1]) < GAN_PX and loai_thay[i] == g["muc"]["loai"]
                for i, p in vi_tri.items())
            if lai:
                self.vua_ghi.remove(g)
                self._hoan_tac(g)

        # đo kích thước các vật trong vùng gắp
        trong = [(i, p, kt) for i, p, kt in vat_full if kt and trong_vung(p) and i not in self.da_ghi]
        for i, _, kt in trong:
            self._kt.setdefault(i, []).append(kt[:2])
            del self._kt[i][:-SO_MAU_KT]

        # 1) vật đang chờ: còn trong vùng -> chờ tiếp; ra khỏi vùng -> bỏ; mất nhận diện -> GIỮ vị trí tối ưu;
        #    mất đủ lâu -> đã lấy ra -> ghi đúng vào vị trí tối ưu đã hiển thị
        if self.cho is not None:
            c = self.cho
            if c["id"] not in vi_tri:                 # tracker đổi id cho cùng vật -> nối lại
                moi = [i for i, p, _ in trong if i != c["id"] and loai_thay[i] == c["vat"][3]
                       and np.hypot(p[0] - c["p"][0], p[1] - c["p"][1]) < GAN_PX]
                if moi:
                    self._kt[moi[0]] = self._kt.get(c["id"], []) + self._kt.get(moi[0], [])
                    c["id"] = moi[0]
            if c["id"] in vi_tri:
                if trong_vung(vi_tri[c["id"]]):
                    c["luc_thay"], c["p"] = bay_gio, vi_tri[c["id"]]
                else:
                    self.cho = None                       # chạy tiếp theo băng tải, không phải lấy ra
            elif bay_gio - c["luc_thay"] > MAT_GIAY:
                if self._ghi(c["vat"], "tu dong", c["o"][0], c["khoa"]):
                    self.vua_ghi.append({"id": c["id"], "p": c["p"], "luc": bay_gio, "muc": self.nhat_ky[-1]})
                self.cho = None
            else:                                         # đang mất nhận diện: vẫn hiện vị trí tối ưu cũ
                self.vat, self.o, self.tt_kh = c["vat"], c["o"], c.get("tt")
                self.mat_nd = max(bay_gio - c["luc_thay"], 1e-3)
                return

        # 2) vật trong vùng gắp hiện tại
        if not trong:
            return
        tam = np.array([gx + gw / 2, gy + gh / 2])
        i = min(trong, key=lambda v: np.hypot(*(np.array(v[1]) - tam)))[0]
        if len(self._kt[i]) < 5:            # đợi đo đủ 5 khung cho kích thước ổn định
            return
        self.vat = self._vat_tu_so_do(i)
        _, dai, rong, loai, _, _ = self.vat
        self.o, self.tt_kh = self.ke_hoach(dai, rong, float(LOAI_HOP[loai][2]) if loai else 2.0, loai)
        if self.o and (self.cho is None or self.cho["id"] == i):
            p = next(p for j, p, _ in trong if j == i)
            self.cho = {"id": i, "vat": self.vat, "o": self.o, "tt": self.tt_kh, "khoa": self._khoa(),
                        "luc_thay": bay_gio, "p": p}

    def _hoan_tac(self, g):
        """Xóa 1 lần tự ghi nhầm (vật vẫn còn trên băng tải)."""
        muc = g["muc"]
        k = next((k for k, v in enumerate(self.nhat_ky) if v is muc), None)
        if k is None:
            return
        self.nhat_ky.pop(k)
        for s, v in enumerate(self.nhat_ky, 1):
            v["stt"] = s
        self.da_ghi.discard(g["id"])
        self._da_bao_day = self.day()
        self.luu()
        self._tinh_truoc()
        self.thong_bao = (f"Hoan tac: vat #{g['id']} van con tren bang tai (mat dau tam thoi)", time.time())
        print(f"Hoàn tác: vật #{g['id']} (hộp {muc['loai']}) xuất hiện lại -> chưa được lấy ra, bỏ lần ghi.")

    def dat(self):
        """Ghi tay vật đang gắp vào vị trí tối ưu đang hiển thị (phím d)."""
        if self.vat is None or not self.o or not self._ghi(self.vat, "phim d", self.o[0], self._khoa_cua_o()):
            return False
        self.cho = None
        return True

    def _khoa_cua_o(self):
        return self.cho["khoa"] if self.cho and self.cho["o"] is self.o else self._khoa()

    def bo_cuoi(self):
        if self.nhat_ky:
            v = self.nhat_ky.pop()
            self.da_ghi.discard(v["id_vat"])
            self._da_bao_day = self.day()
            self.luu()
            self._tinh_truoc()
            print(f"Đã bỏ vật #{v['stt']} (hộp {v['loai']}) khỏi thùng.")

    def xoa_het(self):
        self.nhat_ky, self.da_ghi, self.cho, self._da_bao_day = [], set(), None, False
        self.vua_ghi = []
        self.luu()
        self._tinh_truoc()
        print("Đã xóa hết vật trong thùng.")

    def lap_day(self):
        """% diện tích ĐÁY thùng đã được phủ (nhìn từ trên xuống)."""
        if not self.kich:
            return 0.0
        m = np.zeros((int(self.kich[1]), int(self.kich[0])), bool)
        for x, y, w, h, _, _ in self.da_xep:
            m[int(y + KHE / 2):int(y + h - KHE / 2), int(x + KHE / 2):int(x + w - KHE / 2)] = True
        return 100 * m.mean()

    def the_tich(self):
        """% thể tích thùng đã dùng."""
        if not self.kich:
            return 0.0
        v = sum((w - KHE) * (h - KHE) * dz for _, _, w, h, _, dz in self.da_xep)
        return 100 * v / (self.kich[0] * self.kich[1] * CAO_THUNG)

    def tam_toi_uu_px(self):
        if not self.o:
            return None
        x, y, w, h = self.o[0][:4]
        return tuple(self._px([(x + w / 2, y + h / 2)])[0])

    # ---------- vẽ ----------
    def _ve_o(self, view, r, mau, day, to_mau=False, alpha=0.35):
        x, y, w, h = r[:4]
        p = np.int32(self._px(_goc4((x + KHE / 2, y + KHE / 2, w - KHE, h - KHE))))
        if to_mau:
            lop = view.copy()
            cv2.fillPoly(lop, [p], mau)
            cv2.addWeighted(lop, alpha, view, 1 - alpha, 0, view)
        cv2.polylines(view, [p], True, mau, day)

    def ve(self, view):
        """Vẽ vùng gắp, thùng, vật đã xếp, các ô chia và vị trí tối ưu. Trả các dòng chữ thông tin."""
        dong = []
        if self.gap_px:
            x, y, w, h = self.gap_px
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 140, 255), 2)
            cv2.putText(view, "VUNG GAP", (x + 4, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2)
        if self.kich is None:
            dong.append("t: khoanh THUNG tren ban | p: khoanh VUNG GAP")
            return dong
        day = self.day()
        g = np.int32(_goc4(self.thung_px))
        mau_thung = (0, 0, 255) if day else (255, 0, 255)
        cv2.polylines(view, [g], True, mau_thung, 3 if day else 2)
        cv2.putText(view, f"THUNG {self.kich[0]:.0f}x{self.kich[1]:.0f}x{CAO_THUNG:.0f}mm" + (" - DAY" if day else ""),
                    (int(g[0][0]), int(g[0][1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mau_thung, 2)
        for r, v in sorted(zip(self.da_xep, self.nhat_ky), key=lambda t: t[0][4]):   # tầng thấp vẽ trước
            tang = v.get("tang", 1)
            xam = max(60, 170 - 30 * (tang - 1))                                       # tầng càng cao càng đậm
            self._ve_o(view, r, (xam, xam, xam), 1, to_mau=True, alpha=0.6)
            x, y, w, h = r[:4]
            c = np.int32(self._px([(x + w / 2, y + h / 2)])[0])
            cv2.putText(view, (v["loai"] or "?") + (f"^{tang}" if tang > 1 else ""), (int(c[0]) - 8, int(c[1]) + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        for r in self.o[1:]:
            self._ve_o(view, r, (0, 255, 255), 1)

        dong.append(f"Thung {self.kich[0]:.0f}x{self.kich[1]:.0f}x{CAO_THUNG:.0f} mm | da dat {len(self.nhat_ky)} vat | "
                    f"day {self.lap_day():.0f}% | the tich {self.the_tich():.0f}%")
        if self.dv == "mm" and self.kich_do and max(abs(a - b) for a, b in zip(self.kich_do, self.kich)) > 10:
            dong.append(f"Luu y: vung khoanh do duoc {self.kich_do[0]:.0f}x{self.kich_do[1]:.0f} mm "
                        f"(khoanh sat long thung / hieu chuan lai)")
        con = self.con_lai()
        dong.append("Con lai: " + "  ".join(f"{t} {max(n, 0)}/{LOAI_HOP[t][3]}" for t, n in con.items()))
        thua = [t for t, n in con.items() if n < 0]
        if thua:
            dong.append(f"Canh bao: so hop {', '.join(thua)} da ghi nhieu hon so luong that (u: bo bot)")
        if day:
            dong.append("THUNG DAY: khong con cho cho cac hop con lai! (c: xoa het)")
        elif self.het_hop():
            dong.append("Da xep het cac hop trong danh muc.")
        if self.thong_bao[0] and time.time() - self.thong_bao[1] < 3:
            dong.append(self.thong_bao[0])
        if self.gap_px is None:
            dong.append("p: khoanh VUNG GAP tren bang tai")
        elif self.vat is None:
            if not day:
                dong.append("Cho vat vao vung gap...")
        else:
            i, dai, rong, loai, do_dai, do_rong = self.vat
            if self.mat_nd > 0:
                dong.append(f"Vat #{i} MAT NHAN DIEN {self.mat_nd:.1f}s - giu vi tri toi uu, "
                            f"qua {MAT_GIAY:.1f}s -> ghi vao thung")
            if loai:
                dong.append(f"Vat #{i}: do {do_dai:.1f}x{do_rong:.1f} mm -> HOP {loai} "
                            f"({dai}x{rong}x{LOAI_HOP[loai][2]} mm)")
                if self.con_lai()[loai] <= 0:
                    dong.append(f"Canh bao: da xep du so luong hop {loai}!")
            else:
                dong.append(f"Vat #{i}: do {do_dai:.1f}x{do_rong:.1f} {self.dv} -> KHONG KHOP hop nao, dung so do")
            if self.o:
                x, y, w, h, z, _ = self.o[0]
                mau = (0, 200, 255) if self.mat_nd > 0 else (0, 255, 0)
                self._ve_o(view, self.o[0], mau, 3, to_mau=True)
                c = tuple(int(v) for v in self.tam_toi_uu_px())
                cv2.circle(view, c, 5, (0, 0, 255), -1)
                cv2.putText(view, f"TOI UU T{self._tang(z)}", (c[0] + 6, c[1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, mau, 2)
                xoay = " (xoay 90)" if abs((w - KHE) - dai) > 0.5 else ""
                dong.append(f"Dat tai ({x + KHE / 2:.0f}, {y + KHE / 2:.0f}) mm, tang {self._tang(z)} "
                            f"(z={z:.0f} mm){xoay} | con cho {len(self.o)} vat co nay")
                if self.tt_kh and self.tt_kh.get("kv_mm3") is not None:
                    dong.append(f"Ke hoach: {self.tt_kh['ung_vien']} ung vien, {self.tt_kh['thu']} lan mo phong thu, "
                                f"ky vong xep {self.tt_kh['kv_mm3']:.0f} mm3")
                dong.append("Lay vat ra -> tu ghi | d: ghi tay  u: bo  c: xoa het  l: in danh sach")
            else:
                dong.append("KHONG CON CHO cho vat nay trong thung!")
        return dong
