"""Học vị trí ĐẦU robot từ ảnh bạn tự chấm điểm.

  python "Write 2_kiem_tra_nhan.py" robot     1) chấm đầu robot trên từng ảnh
  python "Write 3_train.py" robot             2) train, lưu mo_hinh_dau_robot.pt
  python "Write 4_nhan_dien.py"               3) chạy: gốc, đầu, đang hoạt động hay đứng yên

Phím khi chấm: bấm chuột trái vào đầu kẹp (tự sang ảnh sau) | a ảnh trước | d ảnh sau
  n không thấy đầu (bị che / ngoài ảnh) | g chọn lại gốc (kéo khung quanh đế)
  t chấm xong, train | q thoát (đã lưu sẵn, mở lại làm tiếp)
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "train_data" / "robot"
FILE_NHAN = DATA / "dau.json"          # {tên ảnh: [x, y] hoặc null}
FILE_DE = DATA / "de_robot.json"
FILE_GOC_ANH = DATA / "goc_anh.json"   # góc trên-trái của vùng robot LÚC CHỤP ảnh
MO_HINH = BASE / "mo_hinh_dau_robot.pt"
TI_LE = 0.5                            # mạng nhìn ảnh thu nhỏ một nửa
TIN_CAY = 0.3                          # thấp hơn thì coi là không thấy đầu


def doc_nhan():
    return json.loads(FILE_NHAN.read_text()) if FILE_NHAN.exists() else {}


# ---------------------------------------------------------------- 1) chấm điểm
def goc_anh(anh_dau):
    """Góc vùng robot lúc chụp. Chụp lại ảnh mới thì lấy theo vùng hiện tại."""
    if not FILE_GOC_ANH.exists() or FILE_GOC_ANH.stat().st_mtime < anh_dau.stat().st_mtime:
        FILE_GOC_ANH.write_text(json.dumps(json.loads((DATA / "vung_robot.json").read_text())[:2]))
    return json.loads(FILE_GOC_ANH.read_text())


def doc_goc(anh_dau):
    """Tâm đế theo toạ độ ảnh chụp, None nếu chưa chọn."""
    gx, gy = goc_anh(anh_dau)
    if not FILE_DE.exists():
        return None
    x, y, w, h = json.loads(FILE_DE.read_text())
    return x + w // 2 - gx, y + h // 2 - gy


def chon_goc(p):
    """Kéo khung quanh đế ngay trên ảnh; lưu theo toạ độ khung hình camera."""
    cua = "Keo khung quanh DE robot (phan dung yen) roi nhan ENTER"
    a = cv2.imread(str(p))
    r = cv2.selectROI(cua, a, showCrosshair=True)
    cv2.destroyWindow(cua)
    if not (r[2] and r[3]):
        return None
    gx, gy = goc_anh(min(DATA.glob("*.jpg")))
    FILE_DE.write_text(json.dumps([int(r[0]) + gx, int(r[1]) + gy, int(r[2]), int(r[3])]))
    return int(r[0] + r[2] // 2), int(r[1] + r[3] // 2)


def gan():
    ds = sorted(DATA.glob("*.jpg"))
    if not ds:
        raise SystemExit("Chưa có ảnh trong dataset/train_data/robot.")
    nhan = doc_nhan()
    goc = doc_goc(ds[0])
    if goc is None:                                     # chưa có gốc: chọn ngay
        goc = chon_goc(ds[0])
    ket_qua = None
    z = min(1.4, 850 / cv2.imread(str(ds[0])).shape[0])  # phóng to nhưng vẫn vừa màn hình
    chuot, bam = [0, 0], []

    def su_kien(e, x, y, *_):
        chuot[:] = x, y
        if e == cv2.EVENT_LBUTTONDOWN:
            bam.append((round(x / z), round(y / z)))

    ten = "Cham DAU robot"
    cv2.namedWindow(ten)
    cv2.setMouseCallback(ten, su_kien)
    i = next((k for k, p in enumerate(ds) if p.name not in nhan), 0)
    while True:
        p = ds[i]
        view = cv2.resize(cv2.imread(str(p)), None, fx=z, fy=z)
        g = (int(goc[0] * z), int(goc[1] * z)) if goc else None
        if g:
            cv2.drawMarker(view, g, (0, 255, 255), cv2.MARKER_CROSS, 28, 2)
            cv2.line(view, g, tuple(chuot), (0, 200, 200), 1)
        cu = nhan.get(p.name)
        if cu:
            d = (int(cu[0] * z), int(cu[1] * z))
            if g:
                cv2.line(view, g, d, (0, 255, 0), 2)
            cv2.circle(view, d, 8, (0, 0, 255), 2)
        trang = "KHONG THAY DAU" if p.name in nhan and cu is None else ("da cham" if cu else "chua cham")
        cv2.putText(view, f"{i + 1}/{len(ds)}  {trang}  (da lam {len(nhan)})", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(ten, view)
        key = cv2.waitKey(20) & 0xFF
        moi = None
        if bam:
            nhan[p.name], moi = list(bam.pop()), 1
            bam.clear()
        elif key == ord("n"):
            nhan[p.name], moi = None, 1
        elif key in (ord("d"), ord(" ")):
            i = min(i + 1, len(ds) - 1)
        elif key == ord("a"):
            i = max(i - 1, 0)
        elif key == ord("q"):
            break
        elif key == ord("t"):
            ket_qua = "train"
            break
        elif key == ord("g"):
            goc = chon_goc(p) or goc
        if moi:
            FILE_NHAN.write_text(json.dumps(nhan, indent=1))
            i = min(i + 1, len(ds) - 1)
    cv2.destroyAllWindows()
    print(f"Đã chấm {len(nhan)}/{len(ds)} ảnh, lưu ở {FILE_NHAN}")
    return ket_qua


# ---------------------------------------------------------------- 2) mạng và train
def khoi(vao, ra):
    return nn.Sequential(nn.Conv2d(vao, ra, 3, 1, 1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(),
                         nn.Conv2d(ra, ra, 3, 1, 1, bias=False), nn.BatchNorm2d(ra), nn.ReLU())


class MangDau(nn.Module):
    """U-Net nhỏ, trả bản đồ xác suất 'đây là đầu robot'."""

    def __init__(self, c=12):
        super().__init__()
        self.x1, self.x2, self.x3 = khoi(3, c), khoi(c, 2 * c), khoi(2 * c, 4 * c)
        self.day = khoi(4 * c, 8 * c)
        self.l3, self.l2, self.l1 = khoi(12 * c, 4 * c), khoi(6 * c, 2 * c), khoi(3 * c, c)
        self.ra = nn.Conv2d(c, 1, 1)
        nn.init.constant_(self.ra.bias, -5.0)       # ban đầu coi như chỗ nào cũng không phải đầu

    def forward(self, x):
        a = self.x1(x)
        b = self.x2(F.max_pool2d(a, 2))
        d = self.x3(F.max_pool2d(b, 2))
        y = self.day(F.max_pool2d(d, 2))
        for lop, tat in ((self.l3, d), (self.l2, b), (self.l1, a)):
            y = lop(torch.cat([F.interpolate(y, size=tat.shape[2:]), tat], 1))
        return self.ra(y)[:, 0]


def vao_mang(a):
    """Ảnh BGR đã thu nhỏ -> tensor, đệm cho chia hết cho 8."""
    h, w = a.shape[:2]
    a = cv2.copyMakeBorder(a, 0, -h % 8, 0, -w % 8, cv2.BORDER_REFLECT)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255 - 0.5


def bien_doi(a, d):
    """Xoay, co giãn, dịch, đổi sáng ngẫu nhiên; điểm đầu đi theo."""
    h, w = a.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-20, 20), random.uniform(0.85, 1.15))
    m[:, 2] += (random.uniform(-30, 30), random.uniform(-20, 20))
    a = cv2.warpAffine(a, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    if d is not None:
        d = m @ (d[0], d[1], 1)
        if not (0 <= d[0] < w and 0 <= d[1] < h):
            d = None
    a = cv2.convertScaleAbs(a, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-25, 25))
    return a, d


def dich_den(d, h, w):
    """Đốm Gauss tại vị trí đầu; không thấy đầu thì toàn 0."""
    if d is None:
        return torch.zeros(h, w)
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    return torch.exp(-((x - float(d[0])) ** 2 + (y - float(d[1])) ** 2) / (2 * 5.0 ** 2))


@torch.no_grad()
def tim_dau(mang, a):
    """a: ảnh BGR cỡ gốc. Trả ((x, y), độ tin cậy)."""
    mang.eval()
    nho = cv2.resize(a, None, fx=TI_LE, fy=TI_LE)
    p = torch.sigmoid(mang(vao_mang(nho)[None])[0])[:nho.shape[0], :nho.shape[1]]
    i = int(p.argmax())
    y, x = divmod(i, nho.shape[1])
    return (x / TI_LE, y / TI_LE), float(p[y, x])


def train(so_vong=60):
    nhan = doc_nhan()
    mau = []
    for p in sorted(DATA.glob("*.jpg")):
        if p.name in nhan:
            a = cv2.resize(cv2.imread(str(p)), None, fx=TI_LE, fy=TI_LE)
            d = nhan[p.name]
            mau.append((a, None if d is None else np.array(d) * TI_LE))
    co_dau = sum(d is not None for _, d in mau)
    if co_dau < 80:
        raise SystemExit(f"Mới chấm {co_dau} ảnh thấy đầu, cần ít nhất 80. "
                         'Chạy: python "Write 2_kiem_tra_nhan.py" robot')
    random.seed(0)
    torch.manual_seed(0)
    # Chia theo cụm 10 ảnh liền nhau để ảnh gần giống không nằm ở cả 2 tập
    tr = [s for i, s in enumerate(mau) if (i // 10) % 5 != 4]
    va = [s for i, s in enumerate(mau) if (i // 10) % 5 == 4]
    print(f"Train {len(tr)} ảnh, kiểm tra {len(va)} ảnh")
    mang = MangDau()
    opt = torch.optim.AdamW(mang.parameters(), lr=3e-3)
    lich = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, epochs=so_vong,
                                               steps_per_epoch=(len(tr) + 7) // 8)
    tot = (-1, -1e9)
    for vong in range(1, so_vong + 1):
        mang.train()
        random.shuffle(tr)
        sai = 0.0
        for i in range(0, len(tr), 8):
            lo = [bien_doi(a, d) for a, d in tr[i:i + 8]]
            x = torch.stack([vao_mang(a) for a, _ in lo])
            h, w = lo[0][0].shape[:2]
            y = torch.stack([dich_den(d, h, w) for _, d in lo])
            out = mang(x)[:, :h, :w]
            mat = F.binary_cross_entropy_with_logits(out, y, pos_weight=torch.tensor(20.0))
            opt.zero_grad()
            mat.backward()
            opt.step()
            lich.step()
            sai += mat.item() * len(lo)
        lech = []
        for a, d in va:
            if d is None:
                continue
            (px, py), _ = tim_dau(mang, cv2.resize(a, None, fx=1 / TI_LE, fy=1 / TI_LE))
            lech.append(np.hypot(px - d[0] / TI_LE, py - d[1] / TI_LE))
        if not lech:
            raise SystemExit("Tập kiểm tra không có ảnh nào thấy đầu, hãy chấm thêm.")
        dung = sum(e <= 25 for e in lech)
        giua = float(np.median(lech))
        print(f"Vòng {vong}/{so_vong}  sai số {sai / len(tr):.3f}  lệch giữa {giua:.0f} px  "
              f"lệch dưới 25 px: {dung}/{len(lech)}", flush=True)
        if (dung, -giua) >= tot:
            tot = (dung, -giua)
            torch.save(mang.state_dict(), MO_HINH)
    print(f"Đã lưu {MO_HINH.name}: {tot[0]} ảnh kiểm tra lệch dưới 25 px, lệch giữa {-tot[1]:.0f} px.")


def nap():
    """Mạng đã train, hoặc None nếu chưa train."""
    if not MO_HINH.exists():
        return None
    mang = MangDau()
    mang.load_state_dict(torch.load(MO_HINH, weights_only=True))
    return mang.eval()
