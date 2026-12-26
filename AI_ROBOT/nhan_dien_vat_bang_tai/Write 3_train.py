"""Huấn luyện nhận diện vật trên băng tải theo quy trình (bước 3-9). Không dùng YOLO.

Chạy: python "Write 3_train.py"           train rồi đánh giá
      python "Write 3_train.py" danhgia   chỉ đánh giá model đã lưu
Cần trước: ảnh trong dataset/train_data và nhãn (python "Write 2_kiem_tra_nhan.py" nhan).
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

THU_MUC = Path(__file__).resolve().parent      # thư mục nhan_dien_vat_bang_tai
BASE = THU_MUC.parent                           # thư mục AI_ROBOT (dữ liệu, mô hình, module dùng chung)
spec = importlib.util.spec_from_file_location("w2", THU_MUC / "Write 2_kiem_tra_nhan.py")
w2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w2)               # dùng chung mạng U-Net, cách đọc nhãn, tăng cường

FILE_TT = BASE / "mo_hinh_tach_vat.json"
LOI = w2.DATA / "loi"
NGUONG = 0.8          # độ tin cậy tối thiểu mới tính là có vật
SO_VONG = 70
LO = 8                # batch size
TOC_DO_HOC = 1e-3     # 0.1 quá lớn với AdamW; loss dao động thì hạ xuống 3e-4


# ---------------- bước 3-4: làm sạch và chia tập
def doc_du_lieu():
    """Bỏ ảnh bị đánh dấu, ảnh mờ, ảnh trùng. Trả về [(ảnh, nhãn, tên)]."""
    bo, mau, truoc = w2.bo_qua(), [], None
    mo = trung = 0
    for p in w2.doc("co_vat") + w2.doc("trong")[::5]:
        if p.stem in bo:
            continue
        a = cv2.imread(str(p))
        xam = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        if cv2.Laplacian(xam, cv2.CV_64F).var() < 20:
            mo += 1
            continue
        if p.parent.name == "trong":
            mau.append((a, np.zeros(a.shape[:2], np.uint8), p.stem))
            continue
        nho = cv2.resize(xam, None, fx=0.25, fy=0.25)
        if truoc is not None and (cv2.absdiff(nho, truoc) > 25).mean() < 0.005:
            trung += 1
            continue
        truoc = nho
        m = cv2.imread(str(w2.MASK / f"{p.stem}.png"), 0)
        if m is not None:
            mau.append((a, m, p.stem))
    print(f"[3] Làm sạch: còn {len(mau)} ảnh (bỏ {trung} ảnh trùng, {mo} ảnh mờ)")
    return mau


def chia_tap(mau):
    """70/15/15 theo cụm 10 ảnh liền nhau, để ảnh gần giống không nằm ở 2 tập."""
    tap = {"train": [], "val": [], "test": []}
    for i, s in enumerate(mau):
        k = (i // 10 * 7) % 20              # rải đều các cụm theo thời gian
        tap["train" if k < 14 else "val" if k < 17 else "test"].append(s)
    print("[4] Chia tập: " + ", ".join(f"{k} {len(v)}" for k, v in tap.items()))
    return tap


# ---------------- phát hiện vật từ đầu ra mạng (dùng chung cho test và camera)
@torch.no_grad()
def xac_suat(mang, a):
    """Xác suất từng lớp cho mỗi điểm ảnh: [số lớp, cao, rộng]."""
    mang.eval()
    out = mang(w2.vao_mang(a)[None])[0][:, :a.shape[0], :a.shape[1]]
    return out.softmax(0).numpy()


def phat_hien(mang, a, nguong=NGUONG, p=None):
    """Trả về [{box, tam, goc4, tin_cay}] cho từng vật trong ảnh vùng băng tải.
    p: kết quả xac_suat() nếu đã tính sẵn (để khỏi chạy mạng 2 lần)."""
    p = xac_suat(mang, a) if p is None else p
    lop = p.argmax(0)
    fg = ((lop == 1) | (lop == 2)).astype(np.uint8)   # lớp 3 (robot) không phải vật
    so, cum, tk, _ = cv2.connectedComponentsWithStats((lop == 1).astype(np.uint8))
    ds = []
    for i in range(1, so):
        if tk[i, cv2.CC_STAT_AREA] < 400:
            continue
        loi = (cum == i).astype(np.uint8)                    # phần ruột của 1 vật
        tin = float((p[1] + p[2])[loi > 0].mean())
        if tin < nguong:
            continue
        vat = cv2.dilate(loi, np.ones((5, 5), np.uint8)) & fg     # trả lại phần viền
        vien, _ = cv2.findContours(vat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c = max(vien, key=cv2.contourArea)
        mm = cv2.moments(c)
        ds.append({"box": cv2.boundingRect(c), "tin_cay": tin,
                   "tam": (mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]),
                   "goc4": cv2.boxPoints(cv2.minAreaRect(c)).astype(np.int32)})
    return ds


def vat_tu_nhan(m):
    """Danh sách (box, tâm) đúng, suy ra từ nhãn."""
    so, cum, tk, _ = cv2.connectedComponentsWithStats((m == 1).astype(np.uint8))
    ds = []
    for i in range(1, so):
        if tk[i, cv2.CC_STAT_AREA] < 400:
            continue
        vat = cv2.dilate((cum == i).astype(np.uint8), np.ones((5, 5), np.uint8)) & ((m == 1) | (m == 2))
        x, y, w, h = cv2.boundingRect(vat.astype(np.uint8))
        mm = cv2.moments(vat.astype(np.uint8), binaryImage=True)
        ds.append(((x, y, w, h), (mm["m10"] / mm["m00"], mm["m01"] / mm["m00"])))
    return ds


def iou_box(a, b):
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


# ---------------- bước 8: đánh giá
def danh_gia(mang, mau, luu_loi=False):
    bang = np.zeros((2, 2), int)          # [thật trống/có][đoán trống/có]
    tp = fp = fn = 0
    ious, lech = [], []
    if luu_loi:
        LOI.mkdir(exist_ok=True)
        for f in LOI.glob("*.png"):
            f.unlink()
    for a, m, ten in mau:
        that, doan = vat_tu_nhan(m), phat_hien(mang, a)
        bang[int(bool(that)), int(bool(doan))] += 1
        con, sai = list(doan), False
        for box, tam in that:
            d = max(con, key=lambda d: iou_box(box, d["box"]), default=None)
            if d is None or iou_box(box, d["box"]) < 0.5:
                fn, sai = fn + 1, True
                continue
            con.remove(d)
            tp += 1
            ious.append(iou_box(box, d["box"]))
            lech.append(np.hypot(tam[0] - d["tam"][0], tam[1] - d["tam"][1]))
        fp += len(con)
        if luu_loi and (sai or con):
            view = a.copy()
            for box, _ in that:
                cv2.rectangle(view, box, (0, 255, 0), 2)      # xanh: nhãn
            for d in doan:
                cv2.rectangle(view, d["box"], (0, 0, 255), 1)  # đỏ: mạng đoán
            cv2.imwrite(str(LOI / f"{ten}.png"), view)
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"accuracy": np.trace(bang) / max(bang.sum(), 1), "precision": P, "recall": R,
            "f1": 2 * P * R / max(P + R, 1e-9), "bang": bang,
            "iou": float(np.mean(ious)) if ious else 0.0,
            "lech": float(np.mean(lech)) if lech else 0.0}


# ---------------- bước 5-7: tăng cường và huấn luyện
def huan_luyen(tr, va):
    kho = []                               # các vật cắt rời để dán sát nhau khi tăng cường
    for a, m, _ in tr[::3]:
        so, cum, tk, _ = cv2.connectedComponentsWithStats(((m == 1) | (m == 2)).astype(np.uint8))
        for i in range(1, so):
            x, y, w, h, dt = tk[i]
            if 800 < dt < 8000 and w < a.shape[1] and h < 150:
                kho.append((a[y:y + h, x:x + w],
                            np.where(cum[y:y + h, x:x + w] == i, m[y:y + h, x:x + w], 0)))
    mang = w2.MangTach()
    opt = torch.optim.AdamW(mang.parameters(), lr=TOC_DO_HOC)
    lich = torch.optim.lr_scheduler.OneCycleLR(opt, TOC_DO_HOC, epochs=SO_VONG,
                                               steps_per_epoch=(len(tr) + LO - 1) // LO)
    nang = torch.tensor(w2.NANG)
    tot = -1.0
    print(f"[5-7] Train {SO_VONG} vòng, batch {LO}, learning rate {TOC_DO_HOC}")
    for vong in range(1, SO_VONG + 1):
        mang.train()
        random.shuffle(tr)
        sai = 0.0
        for i in range(0, len(tr), LO):
            lo = [w2.bien_doi(a, m, kho) for a, m, _ in tr[i:i + LO]]
            x = torch.stack([w2.vao_mang(a) for a, _ in lo])
            y = torch.stack([torch.from_numpy(m.astype(np.int64)) for _, m in lo])
            mat = F.cross_entropy(mang(x)[:, :, :y.shape[1], :y.shape[2]], y, weight=nang)
            opt.zero_grad()
            mat.backward()
            opt.step()
            lich.step()
            sai += mat.item() * len(lo)
        kq = danh_gia(mang, va)
        diem = kq["f1"] + kq["iou"]
        luu = vong > 2 and diem > tot
        if luu:
            tot = diem
            torch.save(mang.state_dict(), w2.MO_HINH)
        print(f"  vòng {vong:2d}  loss {sai / len(tr):.3f}  val F1 {kq['f1']:.3f}  "
              f"IoU {kq['iou']:.3f}" + ("  <- lưu" if luu else ""), flush=True)


def main():
    if "robot" in sys.argv:                  # train phần tìm đầu robot
        sys.path.insert(0, str(BASE))
        import robot_dau
        robot_dau.train()
        return
    random.seed(0)
    torch.manual_seed(0)
    mau = doc_du_lieu()
    if len(mau) < 50:
        raise SystemExit('Thiếu dữ liệu. Chạy trước: python "Write 2_kiem_tra_nhan.py" nhan')
    tap = chia_tap(mau)
    if "danhgia" not in sys.argv:
        huan_luyen(list(tap["train"]), tap["val"])
    mang = w2.nap_mang()
    kq = danh_gia(mang, tap["test"], luu_loi=True)
    (tn, fp), (fn, tp) = kq["bang"]
    print(f"\n[8] Đánh giá trên tập TEST (ngưỡng tin cậy {NGUONG})")
    print(f"  Accuracy (ảnh trống/có vật): {kq['accuracy']:.3f}")
    print(f"  Precision {kq['precision']:.3f} | Recall {kq['recall']:.3f} | F1 {kq['f1']:.3f}")
    print(f"  IoU khung {kq['iou']:.3f} | sai số tâm {kq['lech']:.1f} px")
    print(f"  Confusion matrix:          đoán trống   đoán có vật\n"
          f"    thật trống              {tn:8d}   {fp:10d}\n"
          f"    thật có vật             {fn:8d}   {tp:10d}")
    print(f"[9] Ảnh bị sai lưu ở {LOI}")
    h, w = mau[0][0].shape[:2]
    FILE_TT.write_text(json.dumps({"nguong": NGUONG, "kich_thuoc": [w, h]}))


if __name__ == "__main__":
    main()
