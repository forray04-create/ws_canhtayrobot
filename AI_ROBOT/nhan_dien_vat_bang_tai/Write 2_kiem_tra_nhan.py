"""Học CÓ GIÁM SÁT trên dataset/train_data: tự gán nhãn -> rà sửa -> train mạng tách vật.

  python "Write 2_kiem_tra_nhan.py"         hiện MENU: 1 = vật trên băng tải, 2 = gốc và đầu robot
  python "Write 2_kiem_tra_nhan.py" nhan    1) tự tạo nhãn cho ảnh CHƯA có (thêm "lai" để làm lại hết)
  python "Write 2_kiem_tra_nhan.py" xem     2) rà và sửa nhãn
  python "Write 2_kiem_tra_nhan.py" train   3) train, lưu mo_hinh_tach_vat.pt

Phím khi xem: d/SPACE ảnh sau | a ảnh trước | s nhảy 20 ảnh | x bỏ ảnh này khỏi train
  r vẽ lại VẬT (trái chuột: thêm đỉnh, ENTER: xong 1 vật, c: xóa hết, ESC: lưu)
  b vẽ CÁNH TAY ROBOT (cách bấm như trên) | v xóa phần robot của ảnh này
  m xem kết quả mạng đã train | t xác nhận xong, train lại | q về menu

Nhãn: 0 = nền, 1 = ruột vật, 2 = viền vật (để tách hai vật dính nhau), 3 = cánh tay robot.
"""
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THU_MUC = Path(__file__).resolve().parent      # thư mục nhan_dien_vat_bang_tai
BASE = THU_MUC.parent                           # thư mục AI_ROBOT (dữ liệu, mô hình, module dùng chung)
DATA = BASE / "dataset" / "train_data"
MASK = DATA / "mask"
BO = DATA / "bo_qua.txt"
MO_HINH = BASE / "mo_hinh_tach_vat.pt"
SO_LOP = 4                 # nền, ruột vật, viền vật, robot
NANG = [1.0, 2.0, 5.0, 2.0]  # trọng số từng lớp khi tính loss (viền hiếm nên nặng hơn)
sys.path.insert(0, str(BASE / "pipeline"))
from t2_tach_nen import tim_mat_bang      # noqa: E402  (tìm hai mép mặt băng xanh)


def doc(thu_muc):
    return sorted((DATA / thu_muc).glob("*.jpg"))


def bo_qua():
    return set(BO.read_text().split()) if BO.exists() else set()


# ---------------------------------------------------------------- 1) tự gán nhãn
def ba_lop(vat):
    """Mask vật (0/1) -> ảnh nhãn 0 nền, 1 ruột, 2 viền."""
    nhan = np.zeros_like(vat)
    so, cum = cv2.connectedComponents(vat)
    k = np.ones((5, 5), np.uint8)
    for i in range(1, so):
        mot = (cum == i).astype(np.uint8)
        ruot = cv2.erode(mot, k)
        nhan[mot > 0] = 2
        nhan[ruot > 0] = 1
    return nhan


def tu_gan_nhan():
    trong = [cv2.imread(str(p)) for p in doc("trong")]
    if not trong:
        raise SystemExit("Chưa có ảnh trống trong dataset/train_data/trong.")
    nen_lab = np.stack([cv2.cvtColor(a, cv2.COLOR_BGR2LAB) for a in trong[::4]]).astype(np.float32)
    nho = nen_lab[:, ::8, ::8, 0]
    trai, phai = tim_mat_bang(np.median(nen_lab, axis=0))
    MASK.mkdir(exist_ok=True)
    ds = doc("co_vat")
    if "lai" not in sys.argv:                 # giữ nguyên nhãn đã có (kể cả nhãn sửa tay)
        ds = [p for p in ds if not (MASK / f"{p.stem}.png").exists()]
    print(f"Cần gán nhãn {len(ds)} ảnh")
    for n, p in enumerate(ds, 1):
        a = cv2.imread(str(p))
        lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Ánh sáng thay đổi: lấy 7 ảnh trống giống ảnh này nhất làm nền
        lech = np.median(np.abs(nho - lab[::8, ::8, 0]), axis=(1, 2))
        nen = np.median(nen_lab[np.argsort(lech)[:7]], axis=0)
        mau = np.hypot(lab[:, :, 1] - nen[:, :, 1], lab[:, :, 2] - nen[:, :, 2])
        sang = np.abs(lab[:, :, 0] - nen[:, :, 0])
        ycc = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb)
        da = (ycc[:, :, 1] > 142) & (ycc[:, :, 2] < 125)            # màu da tay
        dam = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)[:, :, 1] < 110     # vật xám/đen: ít màu
        vat = (((sang > 35) | (mau > 14)) & dam & ~da).astype(np.uint8)
        vat[:, :trai + 4] = 0
        vat[:, max(phai - 4, 0):] = 0
        vat = cv2.morphologyEx(vat, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        vat = cv2.morphologyEx(vat, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        vien, _ = cv2.findContours(vat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        sach = np.zeros_like(vat)
        # Bỏ đốm nhỏ, vạch mảnh dọc ray, và mảng quá lớn (ảnh bị che tối)
        giu = [c for c in vien if 800 < cv2.contourArea(c) < 0.25 * vat.size
               and min(cv2.minAreaRect(c)[1]) > 15]
        cv2.drawContours(sach, giu, -1, 1, -1)
        moi = ba_lop(sach)
        cu = cv2.imread(str(MASK / f"{p.stem}.png"), 0)
        if cu is not None:
            moi[cu == 3] = 3                   # giữ cánh tay robot đã vẽ tay
        cv2.imwrite(str(MASK / f"{p.stem}.png"), moi)
        if n % 100 == 0 or n == len(ds):
            print(f"  đã gán nhãn {n}/{len(ds)}")
    print('Xong. Hãy rà lại: python "Write 2_kiem_tra_nhan.py" xem')


# ---------------------------------------------------------------- 3) mạng và train
def khoi(vao, ra):
    return nn.Sequential(nn.Conv2d(vao, ra, 3, 1, 1, bias=False), nn.BatchNorm2d(ra), nn.ReLU(),
                         nn.Conv2d(ra, ra, 3, 1, 1, bias=False), nn.BatchNorm2d(ra), nn.ReLU())


class MangTach(nn.Module):
    """U-Net nhỏ tự dựng: thu nhỏ để hiểu bối cảnh, phóng to lại để vẽ đúng đường viền."""

    def __init__(self, c=12, so_lop=SO_LOP):
        super().__init__()
        self.x1, self.x2, self.x3 = khoi(3, c), khoi(c, 2 * c), khoi(2 * c, 4 * c)
        self.day = khoi(4 * c, 8 * c)
        self.l3, self.l2, self.l1 = khoi(12 * c, 4 * c), khoi(6 * c, 2 * c), khoi(3 * c, c)
        self.ra = nn.Conv2d(c, so_lop, 1)

    def forward(self, x):
        a = self.x1(x)
        b = self.x2(F.max_pool2d(a, 2))
        d = self.x3(F.max_pool2d(b, 2))
        y = self.day(F.max_pool2d(d, 2))
        for lop, tat in ((self.l3, d), (self.l2, b), (self.l1, a)):
            y = lop(torch.cat([F.interpolate(y, size=tat.shape[2:]), tat], 1))
        return self.ra(y)


def nap_mang(file=MO_HINH):
    """Nạp mô hình đã lưu; tự nhận bản cũ 3 lớp hay bản mới 4 lớp."""
    sd = torch.load(file, weights_only=True)
    mang = MangTach(so_lop=sd["ra.weight"].shape[0])
    mang.load_state_dict(sd)
    return mang.eval()


def vao_mang(a):
    """Ảnh BGR -> tensor, đệm cho chia hết cho 8."""
    h, w = a.shape[:2]
    a = cv2.copyMakeBorder(a, 0, -h % 8, 0, -w % 8, cv2.BORDER_REFLECT)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).float() / 255 - 0.5


def bien_doi(a, m, kho):
    """Lật, đổi sáng, dán thêm một vật SÁT vật khác để mạng học chỗ tiếp xúc."""
    a, m = a.copy(), m.copy()
    if random.random() < 0.5 and kho:
        crop, cm = random.choice(kho)
        h, w = cm.shape
        so, _, tk, _ = cv2.connectedComponentsWithStats(((m == 1) | (m == 2)).astype(np.uint8))
        if so > 1:
            x, y, bw, bh, _ = tk[random.randrange(1, so)]
            y2 = y + bh - 3 if y + bh + h < a.shape[0] else y - h + 3
            x2 = int(np.clip(x + random.randint(-w // 2, w // 2), 0, a.shape[1] - w))
            if 0 <= y2 <= a.shape[0] - h:
                a[y2:y2 + h, x2:x2 + w][cm > 0] = crop[cm > 0]
                m[y2:y2 + h, x2:x2 + w][cm > 0] = cm[cm > 0]
    for truc in (0, 1):
        if random.random() < 0.5:
            a, m = np.flip(a, truc), np.flip(m, truc)
    dich = random.randint(-60, 60)
    a, m = np.roll(a, dich, 0), np.roll(m, dich, 0)
    a = cv2.convertScaleAbs(np.ascontiguousarray(a), alpha=random.uniform(0.7, 1.25),
                            beta=random.uniform(-25, 25))
    return a, np.ascontiguousarray(m)


def doc_mau():
    """(ảnh, nhãn) theo thứ tự thời gian, bỏ ảnh gần trùng ảnh trước."""
    bo, mau, truoc = bo_qua(), [], None
    for p in doc("co_vat") + doc("trong")[::6]:
        if p.stem in bo:
            continue
        a = cv2.imread(str(p))
        nho = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25)
        if truoc is not None and (cv2.absdiff(nho, truoc) > 25).mean() < 0.005:
            continue
        truoc = nho
        if p.parent.name == "trong":
            m = np.zeros(a.shape[:2], np.uint8)
        else:
            m = cv2.imread(str(MASK / f"{p.stem}.png"), 0)
        if m is not None:
            mau.append((a, m))
    return mau


def dem_vat(lop):
    """Lấy phần RUỘT (bỏ viền) rồi đếm -> hai vật dính nhau sẽ rời ra."""
    so, _, tk, _ = cv2.connectedComponentsWithStats((lop == 1).astype(np.uint8))
    return sum(tk[i, cv2.CC_STAT_AREA] > 400 for i in range(1, so))


def train(so_vong=12):
    mau = doc_mau()
    if len(mau) < 40:
        raise SystemExit(f"Chỉ có {len(mau)} ảnh khác nhau, cần thêm ảnh hoặc chạy bước 'nhan'.")
    random.seed(0)
    torch.manual_seed(0)
    # Chia theo cụm 20 ảnh liền nhau để ảnh gần giống không nằm ở cả 2 tập
    tr = [s for i, s in enumerate(mau) if (i // 20) % 5 != 4]
    va = [s for i, s in enumerate(mau) if (i // 20) % 5 == 4]
    print(f"{len(mau)} ảnh sau khi bỏ trùng: train {len(tr)}, kiểm tra {len(va)}")
    kho = []
    for a, m in tr[::3]:
        so, cum, tk, _ = cv2.connectedComponentsWithStats(((m == 1) | (m == 2)).astype(np.uint8))
        for i in range(1, so):
            x, y, w, h, dt = tk[i]
            if 800 < dt < 8000 and w < a.shape[1] and h < 150:
                kho.append((a[y:y + h, x:x + w], np.where(cum[y:y + h, x:x + w] == i,
                                                          m[y:y + h, x:x + w], 0)))
    mang = MangTach()
    opt = torch.optim.AdamW(mang.parameters(), lr=3e-3)
    lich = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, epochs=so_vong,
                                               steps_per_epoch=(len(tr) + 7) // 8)
    nang = torch.tensor(NANG)
    tot = -1.0
    for vong in range(1, so_vong + 1):
        mang.train()
        random.shuffle(tr)
        sai = 0.0
        for i in range(0, len(tr), 8):
            lo = [bien_doi(a, m, kho) for a, m in tr[i:i + 8]]
            x = torch.stack([vao_mang(a) for a, _ in lo])
            y = torch.stack([torch.from_numpy(m.astype(np.int64)) for _, m in lo])
            out = mang(x)[:, :, :y.shape[1], :y.shape[2]]
            mat = F.cross_entropy(out, y, weight=nang)
            opt.zero_grad()
            mat.backward()
            opt.step()
            lich.step()
            sai += mat.item() * len(lo)
        giao = hop = dung = 0
        for a, m in va:
            lop = du_doan(mang, a)
            v_doan, v_that = (lop == 1) | (lop == 2), (m == 1) | (m == 2)
            giao += (v_doan & v_that).sum()
            hop += (v_doan | v_that).sum()
            dung += dem_vat(lop) == dem_vat(m)
        iou = giao / max(hop, 1)
        print(f"Vòng {vong}/{so_vong}  sai số {sai / len(tr):.3f}  IoU vật {iou:.3f}  "
              f"đúng số vật {dung}/{len(va)}", flush=True)
        if iou >= tot:
            tot = iou
            torch.save(mang.state_dict(), MO_HINH)
    print(f"Đã lưu {MO_HINH.name}. (IoU so với nhãn tự tạo, hãy rà nhãn để số này đáng tin.)")


@torch.no_grad()
def du_doan(mang, a):
    mang.eval()
    lop = mang(vao_mang(a)[None])[0].argmax(0).numpy().astype(np.uint8)
    return lop[:a.shape[0], :a.shape[1]]


# ---------------------------------------------------------------- 2) rà và sửa nhãn
def ve_chong(a, m):
    view = a.copy()
    view[m == 1] = (0.5 * view[m == 1] + (0, 127, 0)).astype(np.uint8)
    view[m == 2] = (0, 0, 255)
    view[m == 3] = (0.5 * view[m == 3] + (127, 0, 127)).astype(np.uint8)   # tím: robot
    return view


def ve_lai(win, a, robot=False):
    """Vẽ đa giác cho từng vật (robot=True: cho cánh tay). Trả về mask, hoặc None."""
    diem, xong = [], []

    def bam(su_kien, x, y, *_):
        if su_kien == cv2.EVENT_LBUTTONDOWN:
            diem.append((x, y))

    cv2.setMouseCallback(win, bam)
    while True:
        view = a.copy()
        for d in xong:
            cv2.polylines(view, [d], True, (255, 0, 255) if robot else (0, 255, 0), 2)
        if diem:
            cv2.polylines(view, [np.int32(diem)], False, (0, 255, 255), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(diem) >= 3:
            xong.append(np.int32(diem))
            diem.clear()
        elif key == ord("c"):
            diem.clear()
            xong.clear()
        elif key == 27:
            break
    cv2.setMouseCallback(win, lambda *_: None)
    if not xong:
        return None
    # Ghép từng vật một để hai vật kề nhau vẫn còn đường viền ngăn cách
    nhan = np.zeros(a.shape[:2], np.uint8)
    if robot:
        cv2.fillPoly(nhan, xong, 3)
        return nhan
    for d in xong:
        mot = np.zeros_like(nhan)
        cv2.fillPoly(mot, [d], 1)
        lop = ba_lop(mot)
        nhan[lop > 0] = lop[lop > 0]
    return nhan


def xem():
    files = [p for p in doc("co_vat") if (MASK / f"{p.stem}.png").exists()]
    if not files:
        raise SystemExit('Chưa có nhãn. Chạy trước: python "Write 2_kiem_tra_nhan.py" nhan')
    mang = nap_mang() if MO_HINH.exists() else None
    win, i, dung_mang = "Ra nhan", 0, False
    cv2.namedWindow(win)
    while True:
        p = files[i]
        a = cv2.imread(str(p))
        m = du_doan(mang, a) if dung_mang else cv2.imread(str(MASK / f"{p.stem}.png"), 0)
        view = ve_chong(a, m)
        for k, chu in enumerate((f"{i + 1}/{len(files)}", f"{dem_vat(m)} vat" + (" +ROBOT" if (m == 3).any() else ""),
                                 "BO" if p.stem in bo_qua() else ("MANG" if dung_mang else ""))):
            cv2.putText(view, chu, (3, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        cv2.imshow(win, view)
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("t"):
            cv2.destroyAllWindows()
            return "train"
        if key in (ord("d"), ord(" ")):
            i = min(i + 1, len(files) - 1)
        elif key == ord("a"):
            i = max(i - 1, 0)
        elif key == ord("s"):
            i = min(i + 20, len(files) - 1)
        elif key == ord("x"):                     # đánh dấu bỏ (bấm lại để bỏ đánh dấu)
            BO.write_text("\n".join(sorted(bo_qua() ^ {p.stem})))
        elif key == ord("m") and mang is not None:
            dung_mang = not dung_mang
        elif key == ord("r"):
            moi = ve_lai(win, a)
            if moi is not None:
                cu = cv2.imread(str(MASK / f"{p.stem}.png"), 0)
                if cu is not None:
                    moi[cu == 3] = 3          # giữ phần robot
                cv2.imwrite(str(MASK / f"{p.stem}.png"), moi)
        elif key == ord("b"):                   # vẽ cánh tay robot, ghi đè lên vật bị che
            rb = ve_lai(win, a, robot=True)
            if rb is not None:
                cu = cv2.imread(str(MASK / f"{p.stem}.png"), 0)
                cu = np.zeros(a.shape[:2], np.uint8) if cu is None else cu
                cu[rb == 3] = 3
                cv2.imwrite(str(MASK / f"{p.stem}.png"), cu)
        elif key == ord("v"):
            cu = cv2.imread(str(MASK / f"{p.stem}.png"), 0)
            cu[cu == 3] = 0
            cv2.imwrite(str(MASK / f"{p.stem}.png"), cu)
    cv2.destroyAllWindows()


# ---------------------------------------------------------------- menu
def train_lai(file_mo_hinh, *tham_so):
    """Giữ bản mô hình cũ (.truoc) rồi train qua Write 3."""
    if file_mo_hinh.exists():
        shutil.copy2(file_mo_hinh, file_mo_hinh.with_name(file_mo_hinh.name + ".truoc"))
    print("Đang train, chờ đến khi hiện lại menu...", flush=True)
    subprocess.run([sys.executable, str(THU_MUC / "Write 3_train.py"), *tham_so], cwd=BASE)


def vat_bang_tai():
    if not any(MASK.glob("*.png")):
        tu_gan_nhan()
    if xem() == "train":
        train_lai(MO_HINH)


def goc_dau_robot():
    sys.path.insert(0, str(BASE))
    import robot_dau
    if robot_dau.gan() == "train":
        train_lai(robot_dau.MO_HINH, "robot")


def menu():
    ten = "Menu"
    while True:
        view = np.full((230, 620, 3), 40, np.uint8)
        for i, chu in enumerate(("1: Xac nhan VAT tren bang tai", "2: Xac dinh GOC va DAU robot",
                                 "q: Thoat", "(trong moi phan, bam t de train)")):
            cv2.putText(view, chu, (20, 45 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow(ten, view)
        key = cv2.waitKey(50) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(ten, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("1"), ord("2")):
            cv2.destroyAllWindows()
            try:
                (vat_bang_tai if key == ord("1") else goc_dau_robot)()
            except SystemExit as loi:          # thiếu dữ liệu: báo rồi quay lại menu
                print(loi)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    lenh = {"menu": menu, "nhan": tu_gan_nhan, "xem": vat_bang_tai, "train": train,
            "robot": goc_dau_robot}
    chon = sys.argv[1] if len(sys.argv) > 1 else "menu"
    if chon not in lenh:
        raise SystemExit(__doc__)
    lenh[chon]()
