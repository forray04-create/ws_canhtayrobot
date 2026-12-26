"""Hiệu chuẩn lại camera.

  python hieu_chuan.py vitri                      1) đưa camera về đúng vị trí lúc chụp dữ liệu
  python hieu_chuan.py meo --cot 9 --hang 6 --o 25    2) (nên làm) khử méo ống kính bằng bàn cờ
  python hieu_chuan.py mm --rong 100 --dai 200    3) đổi pixel -> mm trên mặt băng tải (bấm 4 góc)
  python hieu_chuan.py luoi --canh 30 --buoc 39   3b) đổi pixel -> mm bằng bảng AprilGrid (tự động)

--cot, --hang: số góc TRONG của bàn cờ (10x7 ô thì là 9x6). --o: cạnh 1 ô (mm).
--rong, --dai: kích thước thật (mm) của hình chữ nhật bạn sẽ bấm 4 góc.
--canh: cạnh 1 ô mã đen (mm). --buoc: từ mép trái ô mã này tới mép trái ô mã kế bên (mm).
Đổi vị trí camera hoặc ống kính thì phải làm lại.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
FILE_HC = BASE / "hieu_chuan.json"
DATA = BASE / "dataset" / "train_data"
WIN = "Hieu chuan"


def doc_hc():
    return json.loads(FILE_HC.read_text()) if FILE_HC.exists() else {}


def luu_hc(**moi):
    FILE_HC.write_text(json.dumps({**doc_hc(), **moi}, indent=2))
    print(f"Đã lưu vào {FILE_HC.name}")


def khu_meo(diem, hc):
    """Điểm pixel trên ảnh gốc -> điểm pixel đã khử méo."""
    diem = np.float32(diem).reshape(-1, 1, 2)
    if "K" in hc:
        K = np.array(hc["K"])
        diem = cv2.undistortPoints(diem, K, np.array(hc["meo"]), P=K)
    return diem.reshape(-1, 2)


def pixel_sang_mm(x, y, hc=None):
    """Dùng cho robot: tọa độ pixel (khung 1280x720) -> (X, Y) mm trên mặt băng."""
    hc = hc or doc_hc()
    p = khu_meo([(x, y)], hc).reshape(1, 1, 2)
    X, Y = cv2.perspectiveTransform(p, np.array(hc["H"]))[0, 0]
    return float(X), float(Y)


def chu(anh, dong):
    for i, s in enumerate(dong):
        cv2.putText(anh, s, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def do_lech(hien, mau):
    """Độ xê dịch (dx, dy) pixel của ảnh hiện tại so với ảnh mẫu."""
    a, b = (np.float32(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in (mau, hien))
    cua_so = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), tin = cv2.phaseCorrelate(a, b, cua_so)
    return dx, dy, tin


def vi_tri(cap):
    anh = sorted((DATA / "trong").glob("*.jpg"))
    if not anh or not (DATA / "vung.json").exists():
        raise SystemExit("Không có ảnh mẫu trong dataset/train_data/trong.")
    mau = cv2.imread(str(anh[len(anh) // 2]))
    x, y, w, h = json.loads((DATA / "vung.json").read_text())
    print("Chỉnh camera tới khi hai ảnh chồng khít. q: thoát")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        crop = frame[y:y + h, x:x + w]
        dx, dy, tin = do_lech(crop, mau)
        view = frame.copy()
        view[y:y + h, x:x + w] = cv2.addWeighted(crop, 0.5, mau, 0.5, 0)
        dat = abs(dx) < 3 and abs(dy) < 3 and tin > 0.2
        cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0) if dat else (0, 0, 255), 2)
        chu(view, [f"Lech ngang {dx:+.0f} px, doc {dy:+.0f} px (khop {tin:.2f})",
                   "OK - dung vi tri" if dat else "Chinh camera cho hai anh chong khit"])
        cv2.imshow(WIN, view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def meo(cap, cot, hang, o):
    mau = np.zeros((cot * hang, 3), np.float32)
    mau[:, :2] = np.mgrid[0:cot, 0:hang].T.reshape(-1, 2) * o
    thuc, anh_diem = [], []
    print("Đưa bàn cờ nhiều góc nghiêng, nhiều vị trí. SPACE: lấy | c: tính (>=12) | q: thoát")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        xam = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thay, goc = cv2.findChessboardCorners(xam, (cot, hang), flags=cv2.CALIB_CB_FAST_CHECK
                                              | cv2.CALIB_CB_ADAPTIVE_THRESH)
        view = frame.copy()
        if thay:
            cv2.drawChessboardCorners(view, (cot, hang), goc, thay)
        chu(view, [f"Da lay {len(thuc)} anh", "SPACE: lay  c: tinh  q: thoat"])
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and thay:
            goc = cv2.cornerSubPix(xam, goc, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            thuc.append(mau)
            anh_diem.append(goc)
        if key == ord("c") and len(thuc) >= 12:
            sai, K, d, _, _ = cv2.calibrateCamera(thuc, anh_diem, xam.shape[::-1], None, None)
            print(f"Sai số chiếu lại {sai:.2f} px (dưới 0.5 là tốt, trên 1 nên chụp lại)")
            FILE_HC.write_text(json.dumps({"K": K.tolist(), "meo": d.tolist()}, indent=2))
            print("Đã lưu. Giờ chạy tiếp: python hieu_chuan.py mm ...")
            break


def mm(cap, rong, dai):
    hc = doc_hc()
    diem, H = [], None

    def bam(su_kien, x, y, *_):
        if su_kien == cv2.EVENT_LBUTTONDOWN:
            diem.append((x, y))

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, bam)
    print("Bấm 4 góc theo thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái. "
          "Sau đó bấm thử 2 điểm để kiểm tra. r: làm lại | s: lưu | q: thoát")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
        for i, p in enumerate(diem):
            cv2.circle(view, p, 4, (0, 255, 0) if i < 4 else (0, 255, 255), -1)
        dong = [f"Bam goc {len(diem) + 1}/4" if len(diem) < 4 else "s: luu  r: lam lai  q: thoat"]
        if len(diem) >= 4:
            dich = np.float32([(0, 0), (rong, 0), (rong, dai), (0, dai)])
            H = cv2.getPerspectiveTransform(khu_meo(diem[:4], hc).astype(np.float32), dich)
            cv2.polylines(view, [np.int32(diem[:4])], True, (0, 255, 0), 1)
            thu = [pixel_sang_mm(*p, {**hc, "H": H}) for p in diem[4:][-2:]]
            dong += [f"Diem thu: ({X:.1f}, {Y:.1f}) mm" for X, Y in thu]
            if len(thu) == 2:
                dong.append(f"Khoang cach: {np.hypot(*np.subtract(*thu)):.1f} mm (do lai bang thuoc)")
        chu(view, dong)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            diem.clear()
            H = None
        if key == ord("s") and H is not None:
            luu_hc(H=H.tolist(), rong_mm=rong, dai_mm=dai)
            break


def tinh_H_luoi(the, canh, buoc, hc=None):
    """the: {id: 4 góc pixel} của bảng AprilGrid 6x6. canh: cạnh 1 ô mã (mm),
    buoc: khoảng cách tâm 2 ô mã cạnh nhau (mm). Trả (H, sai số trung bình mm, số góc)."""
    hc = hc or {}
    ids = sorted(the)
    anh = khu_meo(np.concatenate([the[i] for i in ids]), hc).astype(np.float32)
    s = canh / 2
    tot = None
    # Chưa biết bảng đánh số từ trên hay dưới, ô mã xoay/lật thế nào -> thử 8 cách, lấy cách khớp nhất
    for hang, goc_x, goc_y in np.ndindex(2, 2, 2):
        hang, goc_x, goc_y = (1 - 2 * v for v in (hang, goc_x, goc_y))
        that = np.float32([(i % 6 * buoc + goc_x * dx, hang * (i // 6) * buoc + goc_y * dy)
                           for i in ids for dx, dy in ((-s, -s), (s, -s), (s, s), (-s, s))])
        H, _ = cv2.findHomography(anh, that, cv2.RANSAC, 3.0)
        if H is None:
            continue
        sai = np.linalg.norm(cv2.perspectiveTransform(anh[:, None], H)[:, 0] - that, axis=1).mean()
        if tot is None or sai < tot[1]:
            tot = (H, sai)
    if tot is None:
        return None, None, len(anh)
    H, sai = tot
    # Xoay trục mm cho khớp hướng ảnh: x sang phải, y xuống dưới
    c = anh.mean(0)
    p = cv2.perspectiveTransform(np.float32([c, c + (50, 0), c + (0, 50)])[:, None], H)[:, 0]
    ex, ey = p[1] - p[0], p[2] - p[0]
    R = np.linalg.inv(np.column_stack([ex / np.linalg.norm(ex), ey / np.linalg.norm(ey)]))
    A = np.eye(3)
    A[:2, :2] = R
    return A @ H, float(sai), len(anh)


def luoi(cap, canh, buoc):
    import doc_bang
    hc = doc_hc()
    bo_doc = doc_bang.tao_bo_doc()
    print("Đặt bảng PHẲNG ở độ cao mặt băng. s: lưu | q: thoát")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        the = doc_bang.doc(bo_doc, frame)
        view = frame.copy()
        for g in the.values():
            cv2.polylines(view, [np.int32(g)], True, (0, 255, 0), 1)
        dong = [f"Doc duoc {len(the)}/36 o ma"]
        H = None
        if len(the) >= 4:
            H, sai, n = tinh_H_luoi(the, canh, buoc, hc)
            if H is not None:
                dong.append(f"{n} goc, sai so {sai:.2f} mm" + ("  (TOT)" if sai < 1 else "  (kiem tra lai --canh/--buoc)"))
                dong.append("s: luu  q: thoat")
        chu(view, dong)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and H is not None:
            luu_hc(H=H.tolist(), cach="apriltag", canh_mm=canh, buoc_mm=buoc, sai_mm=sai)
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("che_do", choices=["vitri", "meo", "mm", "luoi"])
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--cot", type=int, default=9)
    ap.add_argument("--hang", type=int, default=6)
    ap.add_argument("--o", type=float, default=25)
    ap.add_argument("--rong", type=float)
    ap.add_argument("--dai", type=float)
    ap.add_argument("--canh", type=float)
    ap.add_argument("--buoc", type=float)
    args = ap.parse_args()
    if args.che_do == "mm" and not (args.rong and args.dai):
        ap.error("chế độ mm cần --rong và --dai (mm, đo bằng thước)")
    if args.che_do == "luoi" and not (args.canh and args.buoc):
        ap.error("chế độ luoi cần --canh và --buoc (mm, đo bằng thước)")
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened() or not cap.read()[0]:
        raise SystemExit(f"Không mở được camera index={args.cam}")
    try:
        if args.che_do == "vitri":
            vi_tri(cap)
        elif args.che_do == "meo":
            meo(cap, args.cot, args.hang, args.o)
        elif args.che_do == "luoi":
            luoi(cap, args.canh, args.buoc)
        else:
            mm(cap, args.rong, args.dai)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
