"""
CALIB BANG TAI  (camera thuong, gan CO DINH nhin xuong bang)

Cai dat:   pip install opencv-contrib-python numpy
Chay theo thu tu:

  python calib_bang_tai.py bang       # 1. bang DUNG YEN, dat ID 0-3  -> doi pixel sang mm
  python calib_bang_tai.py kiemtra    # 2. click chuot vao anh, so toa do voi thuoc
  python calib_bang_tai.py vantoc     # 3. cat ID 0-3, dan ID 5 len bang, cho bang chay -> mm/s

Them:  --cam 1        chon camera khac
       --src a.mp4    dung video thay camera

Ket qua nam trong calib_bang_tai.json. Dung trong code khac:

  from calib_bang_tai import Calib
  cb = Calib()
  x, y = cb.pixel_sang_bang(u, v)        # mm tren mat bang
  x, y = cb.vi_tri_sau(u, v, T=0.8)      # vi tri vat sau T giay
  vx, vy = cb.van_toc()                  # mm/s

HE TOA DO BANG: goc = tam ID0, X tu ID0 sang ID1, Y sang phia ID2-ID3, mm.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import cv2
import numpy as np

# =========================== CAU HINH: SUA O DAY ===========================
CAM = 1                        # 1 = webcam ngoai, 0 = camera laptop
RONG, CAO = 1280, 720          # do phan giai; YOLO sau nay phai dung DUNG do phan giai nay

# Toa do TAM marker tren mat bang (mm). Nhin tu TREN xuong:
#   (dat bang theo chieu doc nhu anh camera, ID0 o duoi, ID1 o tren)
#
#        ID2 (700,40)                  <- cach ID1 100 mm ve phia tren
#                     ID1 (600,0)
#                       ^ X
#                       |
#        ID3 (100,40)   |              <- cach ID0 100 mm ve phia tren
#                     ID0 (0,0)
#   ID2, ID3 nam ben TRAI chieu ID0 -> ID1, lech 40 mm so voi duong ID0-ID1.
#   REAL CHI CAN DUNG BO CUC (ID nao o dau, ben nao), so gan dung la du:
#   kich thuoc that duoc do bang chinh marker CO_MARKER mm, ket qua in ra khi calib.
REAL = {0: (0, 0), 1: (600, 0), 2: (700, 40), 3: (100, 40)}
# True : di tu ID0 sang ID1 thi ID2, ID3 nam ben PHAI (truc Y huong sang phai truc X)
# False: ID2, ID3 nam ben TRAI
Y_BEN_PHAI = False
CO_MARKER = 30.0               # canh O DEN ngoai cung cua marker (mm) = thuoc do cua calib
ID_VANTOC = 5                  # marker dan len bang de do van toc

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_bang_tai.json")
# ===========================================================================


# ------------------------------- TOAN -------------------------------
def tam_marker(q):
    """Giao diem 2 duong cheo = tam that, ke ca khi camera nhin nghieng."""
    a, c, b, d = [np.array([p[0], p[1], 1.0]) for p in (q[0], q[2], q[1], q[3])]
    p = np.cross(np.cross(a, c), np.cross(b, d))
    return p[:2] / p[2]


def nhan_h(H, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    q = np.c_[pts, np.ones(len(pts))] @ np.asarray(H, float).T
    return q[:, :2] / q[:, 2:]


def dien_tich(q):
    """> 0: nguoc chieu kim dong ho (truc Y huong len)."""
    x, y = np.asarray(q, float).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


# ------------------------------- LUU / DOC -------------------------------
def doc():
    if not os.path.exists(FILE):
        return {}
    with open(FILE, encoding="utf-8") as f:
        return json.load(f)


def luu(d):
    if os.path.exists(FILE):
        shutil.copy(FILE, FILE + ".bak")
    with open(FILE, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    print("=> Da luu", FILE)


class Calib:
    """Doc ket qua calib de dung trong chuong trinh khac."""

    def __init__(self):
        self.d = doc()
        if "H" not in self.d:
            raise RuntimeError('Chua co ma tran H, chay lenh "bang" truoc')

    def pixel_sang_bang(self, u, v):
        """(u, v) pixel tren anh goc -> (x, y) mm tren mat bang."""
        return nhan_h(self.d["H"], khu_meo([[u, v]], self.d))[0]

    def bang_sang_pixel(self, x, y):
        """(x, y) mm tren mat bang -> (u, v) pixel tren anh goc (nguoc voi pixel_sang_bang)."""
        q = nhan_h(np.linalg.inv(np.array(self.d["H"], float)), [[x, y]])
        if "K" in self.d:                        # them meo ong kinh lai de ve dung len anh goc
            K = np.array(self.d["K"], float)
            n = np.c_[(q - K[:2, 2]) / [K[0, 0], K[1, 1]], 1.0]
            q = cv2.projectPoints(n.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K,
                                  np.array(self.d["dist"], float))[0].reshape(-1, 2)
        return q[0]

    def hc(self):
        """Dang dict giong hieu_chuan.json ({"H", "K", "meo"}) de dung voi hieu_chuan.pixel_sang_mm."""
        hc = {"H": self.d["H"]}
        if "K" in self.d:
            hc.update(K=self.d["K"], meo=self.d["dist"])
        return hc

    def van_toc(self):
        if "v" not in self.d:
            raise RuntimeError('Chua co van toc, chay lenh "vantoc" truoc')
        return np.array(self.d["v"], float)

    def vi_tri_sau(self, u, v, T):
        """Vi tri vat sau T giay ke tu luc CHUP anh."""
        return self.pixel_sang_bang(u, v) + self.van_toc() * T


# ------------------------------- ANH -------------------------------
def khu_meo(pts, d):
    pts = np.asarray(pts, float).reshape(-1, 2)
    if "K" not in d:
        return pts
    K = np.array(d["K"], float)
    return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, np.array(d["dist"], float),
                               P=K).reshape(-1, 2)


def tao_detector():
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "ArucoDetector"):              # OpenCV >= 4.7
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return cv2.aruco.ArucoDetector(dic, p).detectMarkers
    p = cv2.aruco.DetectorParameters_create()            # OpenCV cu (Ubuntu 22.04 / Humble)
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return lambda g: cv2.aruco.detectMarkers(g, dic, parameters=p)


def tim_marker(img, detect):
    """-> {id: 4 goc pixel}, tap ID xuat hien nhieu hon 1 lan (bi loai)."""
    c, ids, _ = detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    ra, trung = {}, set()
    if ids is not None:
        for i, q in zip(np.asarray(ids).flatten(), c):
            i = int(i)
            if i in ra:
                trung.add(i)
            ra[i] = np.asarray(q, float).reshape(4, 2)
        cv2.aruco.drawDetectedMarkers(img, c, ids)
    for i in trung:
        del ra[i]
    return ra, trung


class Nguon:
    """Camera hoac video; doc() -> (anh, thoi diem giay)."""

    def __init__(self, a):
        self.file = a.src
        if a.src:
            self.cap = cv2.VideoCapture(a.src)
        elif sys.platform == "win32":                    # Windows: DSHOW + MJPG mo webcam nhanh, du fps o 1280x720
            self.cap = cv2.VideoCapture(a.cam, cv2.CAP_DSHOW)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        else:
            self.cap = cv2.VideoCapture(a.cam)
        if not self.cap.isOpened():
            sys.exit(f"Khong mo duoc {a.src or 'camera ' + str(a.cam)}. Thu --cam 0 hoac --cam 1. "
                     "Neu dung VMware: VM > Removable Devices > camera > Connect.")
        if not a.src:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, RONG)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAO)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n = 0

    def doc(self):
        ok, img = self.cap.read()
        t = self.n / self.fps if self.file else time.monotonic()
        self.n += 1
        return (img if ok else None), t

    def dong(self):
        self.cap.release()
        cv2.destroyAllWindows()


def chu(img, dong, mau=(0, 255, 0)):
    for k, s in enumerate(dong):
        for m, w in (((0, 0, 0), 4), (mau, 1)):
            cv2.putText(img, s, (12, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.65, m, w, cv2.LINE_AA)


def kiem_co_anh(img, d):
    co = [img.shape[1], img.shape[0]]
    if "size" in d and d["size"] != co:
        sys.exit(f"Anh dang la {co} nhung luc calib la {d['size']}. "
                 "Phai dung cung do phan giai, hoac calib lai tu dau.")
    return co


# ------------------------------- 1. BANG TAI -------------------------------
def kiem_real():
    ids = sorted(REAL)
    if len(ids) < 4:
        sys.exit("REAL can it nhat 4 marker")
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            for k in range(j + 1, len(ids)):
                tri = [REAL[ids[i]], REAL[ids[j]], REAL[ids[k]]]
                dai = max(math.dist(tri[0], tri[1]), math.dist(tri[1], tri[2]), math.dist(tri[0], tri[2]))
                if dai == 0 or abs(2 * dien_tich(tri)) / dai < 5:
                    sys.exit(f"ID {ids[i]}, {ids[j]}, {ids[k]} gan nhu thang hang, xep lai REAL")


def khop_theo_marker(H, px, goc, co):
    """Lay CHINH marker lam thuoc: tim H sao cho moi marker thanh hinh vuong canh dung `co` mm
    (Gauss-Newton). Khong can REAL dung tung mm, chi co dinh he truc:
    tam ID0 = (0,0), tam ID1 nam tren truc X. px[0] = tam ID0, px[1] = tam ID1.
    -> (H, sai so goc marker tung ID (mm))"""
    S = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) @ [1, 1j] * co / 2     # 4 goc, thuan kim dong ho
    if Y_BEN_PHAI:                                                           # he truc bi lat -> nguoc chieu
        S = np.conj(S)
    N = np.array([[1 / 640, 0, -1], [0, 1 / 640, -0.5], [0, 0, 1]])          # chuan hoa pixel
    A = H @ np.linalg.inv(N)
    x = (A / A[2, 2]).ravel()[:8]

    def sai_goc(Hx, q):
        m = nhan_h(Hx, q) @ [1, 1j]
        m = m - m.mean()
        a = np.sum(np.conj(S) * m)
        return m - a / abs(a) * S

    def du(x):
        Hx = np.r_[x, 1.0].reshape(3, 3) @ N
        c = nhan_h(Hx, px[:2])
        r = [c[0] / 0.01, [c[1, 1] / 0.01]]                                  # co dinh goc O va huong X
        for q in goc:
            e = sai_goc(Hx, q)
            r += [e.real / 0.1, e.imag / 0.1]                                # goc marker ~0.1 mm
        return np.concatenate(r)
    for _ in range(50):
        r = du(x)
        buoc = 1e-6 * np.maximum(np.abs(x), 1e-3)
        J = np.array([(du(x + np.eye(8)[k] * buoc[k]) - r) / buoc[k] for k in range(8)]).T
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        while np.sum(du(x + dx) ** 2) > np.sum(r ** 2) and np.abs(dx).max() > 1e-12:
            dx = dx / 2
        x = x + dx
        if np.sum(r ** 2) - np.sum(du(x) ** 2) < 1e-9:
            break
    H = np.r_[x, 1.0].reshape(3, 3) @ N
    return H, [float(np.abs(sai_goc(H, q)).max()) for q in goc]


def thu_H(q, gan):
    """q: {id: 4 goc pixel da khu meo}; gan: {id: toa do mm}. -> (H, canh moi marker, sai lech canh, chieu)
    chieu > 0: cac marker nguoc chieu kim dong ho trong he mm."""
    ids = sorted(gan)
    H, _ = cv2.findHomography(np.array([tam_marker(q[i]) for i in ids]), np.array([gan[i] for i in ids], float))
    if H is None:
        return None, {}, float("inf"), 0.0
    mk = {i: nhan_h(H, q[i]) for i in ids}
    canh = {i: [math.dist(m[k], m[(k + 1) % 4]) for k in range(4)] for i, m in mk.items()}
    tb = float(np.median(list(canh.values())))
    sai = max(abs(c - tb) for v in canh.values() for c in v) / max(tb, 1e-9)
    return H, canh, sai, float(np.sign(sum(dien_tich(m) for m in mk.values())))


def chan_doan(q):
    """Thu cac cach dat marker hay nham, bao cach nao khop nhat voi anh."""
    cach = {"dung REAL": {}, "ID2 <-> ID3 doi cho": {2: 3, 3: 2}, "ID0 <-> ID1 doi cho": {0: 1, 1: 0},
            "doi ca ID0<->ID1 va ID2<->ID3": {0: 1, 1: 0, 2: 3, 3: 2}}
    kq = []
    for ten, doi in cach.items():
        gan = {i: REAL[doi.get(i, i)] for i in REAL}
        _, _, sai, chieu = thu_H(q, gan)
        kq.append((sai, ten, chieu))
    tot = min(kq)[0]
    if tot > 0.08:
        print(f"CHAN DOAN: khong cach dat nao khop (lech canh it nhat {tot:.0%}). Kiem tra ID tung marker "
              "(TEST_ArUco.py), giay phang, toa do REAL do tam-tam.")
        return
    # REAL doi xung (ID2, ID3 cach deu 2 dau) nen co the nhieu cach giai thich cung khop anh
    print("CHAN DOAN: anh khop voi (chon 1 cach sua):")
    for sai, ten, chieu in sorted(kq):
        if sai > tot + 0.02:
            continue
        ben = "PHAI" if chieu > 0 else "TRAI"
        sua = []
        if ten != "dung REAL":
            sua.append(f"dat lai marker ({ten}) hoac sua REAL")
        if (chieu > 0) != Y_BEN_PHAI:
            sua.append(f"Y_BEN_PHAI = {chieu > 0}")
        print(f"  - '{ten}', ID2-ID3 ben {ben} chieu ID0->ID1 => " + (" + ".join(sua) or "dung roi"))


def tinh_bang(goc_tb, d):
    """goc_tb: {id: 4 goc pixel trung binh}. Tra ve H hoac None neu sai."""
    ids = sorted(REAL)
    q = {i: khu_meo(goc_tb[i], d) for i in ids}
    px = np.array([tam_marker(q[i]) for i in ids])
    H, canh_mk, sai_canh, chieu = thu_H(q, REAL)
    if H is None:
        print("Khong tinh duoc H"); chan_doan(q); return None
    # REAL chi can dung bo cuc (ID nao o dau, ben nao); kich thuoc that lay tu marker CO_MARKER mm
    if (chieu > 0) != Y_BEN_PHAI:                # chieu cac marker trong he mm phai khop ben dat ID2-ID3
        print(f"SAI CHIEU: dang khai bao ID2, ID3 nam ben {'PHAI' if Y_BEN_PHAI else 'TRAI'} chieu ID0->ID1.")
        chan_doan(q)
        return None
    if sai_canh > 0.25:                          # cac marker to nho khac han nhau -> dat nham ID
        print(f"Cac marker lech kich thuoc nhau {sai_canh:.0%} => REAL sai bo cuc (dat nham ID?)")
        chan_doan(q)
        return None
    tb = float(np.median(list(canh_mk.values())))
    k = CO_MARKER / tb                           # doi ti le cho marker dung CO_MARKER mm
    H = np.diag([k, k, 1.0]) @ H
    H, sai = khop_theo_marker(H, px, [q[i] for i in ids], CO_MARKER)
    vt = nhan_h(H, px)
    print(f"Lay marker {CO_MARKER:.0f} mm lam thuoc. Vi tri tam marker do duoc (mm):")
    for i, p, s in zip(ids, vt, sai):
        print(f"  ID{i}: X={p[0]:7.1f}  Y={p[1]:6.1f}   (REAL ghi {REAL[i]}, goc marker lech {s:.1f} mm)"
              + ("   <-- SAI" if s > 1.5 else ""))
    if max(sai) > 1.5:
        print("=> KHONG luu: marker bi cong / nhan sai goc. Dan phang marker, du sang, roi bam c lai.")
        return None
    if np.any(vt[2:, 1] <= 0):
        print("=> KHONG luu: ID2, ID3 khong nam ve phia +Y. Kiem tra Y_BEN_PHAI."); return None
    print(f"Khoang cach ID0 -> ID1 = {np.linalg.norm(vt[1] - vt[0]):.1f} mm "
          "(lay thuoc do thu, lech vai mm la binh thuong)")
    return H, {i: [round(float(p[0]), 1), round(float(p[1]), 1)] for i, p in zip(ids, vt)}


def ve_he_truc(img, d):
    """Ve goc O, truc X (do), Y (xanh) va tam ID 0-3 len anh."""
    Hi = np.linalg.inv(np.array(d["H"], float))

    def px(p):
        q = nhan_h(Hi, [p])
        if "K" in d:                             # them meo lai de ve dung len anh goc
            K = np.array(d["K"], float)
            n = np.c_[(q - K[:2, 2]) / [K[0, 0], K[1, 1]], 1.0]
            q = cv2.projectPoints(n.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K,
                                  np.array(d["dist"], float))[0].reshape(-1, 2)
        return tuple(int(round(float(v))) for v in q[0])
    for p, m, s in (((60, 0), (0, 0, 255), "X"), ((0, 30), (0, 255, 0), "Y")):
        cv2.arrowedLine(img, px((0, 0)), px(p), m, 3, tipLength=0.2)
        cv2.putText(img, s, px(p), cv2.FONT_HERSHEY_SIMPLEX, 0.8, m, 2)
    for i, p in d.get("marker_mm", REAL).items():
        x, y = px(p)
        cv2.circle(img, (x, y), 5, (0, 255, 255), -1)
        cv2.putText(img, f"ID{i}", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


def lenh_bang(a):
    kiem_real()
    print("REAL (mm):", REAL)
    d = doc()
    ng, detect = Nguon(a), tao_detector()
    gom = None                                   # cac khung hinh dang gom sau khi bam c
    print("Bang DUNG YEN. c = tinh va luu | q = thoat")
    while True:
        img, _ = ng.doc()
        if img is None:
            print("Het hinh / mat camera"); break
        if "K" in d:
            kiem_co_anh(img, d)
        ve = img.copy()
        m, trung = tim_marker(ve, detect)
        thieu = [i for i in sorted(REAL) if i not in m]
        tt = [f"c=luu  q=thoat   thieu ID: {thieu or 'khong'}"]
        if trung & set(REAL):
            tt.append(f"ID {sorted(trung & set(REAL))} bi TRUNG: che marker thua lai")
        chu(ve, tt, (0, 0, 255) if thieu else (0, 255, 0))
        cv2.imshow("calib", ve)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            if thieu:
                print("Chua thay du marker, thieu ID", thieu)
            else:
                gom = []; print("Dang lay 20 khung hinh, giu yen...")
        if gom is None or thieu:
            continue
        gom.append(m)
        if len(gom) < 20:
            continue
        tat = {i: np.array([f[i] for f in gom]) for i in REAL}
        gom = None
        if max(float(v.std(0).max()) for v in tat.values()) > 1.5:
            print("Anh bi rung hoac bang dang chay, giu yen roi bam c lai"); continue
        kq = tinh_bang({i: v.mean(0) for i, v in tat.items()}, d)
        if kq is None:
            continue
        H, vt = kq
        # H moi => van toc cu khong con dung, phai do lai
        d = {x: d[x] for x in ("K", "dist") if x in d}
        d.update(size=[img.shape[1], img.shape[0]], H=H.tolist(), marker_mm={str(i): p for i, p in vt.items()})
        luu(d)
        ve = img.copy(); ve_he_truc(ve, d)
        f = os.path.join(os.path.dirname(FILE), "goc_toa_do.png")
        cv2.imwrite(f, ve)
        print("Anh goc toa do:", f)
        print('Tiep theo: chay "kiemtra", dung roi thi go marker va chay "vantoc".')
        break
    ng.dong()


# ------------------------------- 2. KIEM TRA -------------------------------
def lenh_kiemtra(a):
    cb = Calib()
    ng, detect, bam = Nguon(a), tao_detector(), []
    cv2.namedWindow("calib")
    cv2.setMouseCallback("calib", lambda e, x, y, *_: bam.append((x, y))
                         if e == cv2.EVENT_LBUTTONDOWN else None)

    def mo_ta(ten, u, v):
        p = cb.pixel_sang_bang(u, v)
        return f"{ten}: X={p[0]:.1f} Y={p[1]:.1f} mm"
    print("Click chuot vao diem da do san, hoac dat ID", ID_VANTOC, "len bang. q = thoat")
    da_in = 0
    while True:
        img, _ = ng.doc()
        if img is None:
            print("Het hinh / mat camera"); break
        kiem_co_anh(img, cb.d)
        m, _ = tim_marker(img, detect)
        ve_he_truc(img, cb.d)
        tt = []
        if ID_VANTOC in m:
            tt.append(mo_ta(f"ID{ID_VANTOC}", *tam_marker(m[ID_VANTOC])))
        if bam:
            u, v = bam[-1]
            cv2.drawMarker(img, (u, v), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
            tt.append(mo_ta("Click", u, v))
            if len(bam) != da_in:
                print(tt[-1]); da_in = len(bam)
        chu(img, tt or ["Click vao anh. q=thoat"])
        cv2.imshow("calib", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    ng.dong()


# ------------------------------- 3. VAN TOC -------------------------------
def khop_van_toc(tr):
    """tr: [(t, x, y)] -> (vx, vy), do lech lon nhat so voi chuyen dong deu (mm)."""
    a = np.array(tr); s = a[:, 0] - a[0, 0]
    px, py = np.polyfit(s, a[:, 1], 1), np.polyfit(s, a[:, 2], 1)
    lech = np.hypot(np.polyval(px, s) - a[:, 1], np.polyval(py, s) - a[:, 2])
    return np.array([px[0], py[0]]), float(lech.max())


def lenh_vantoc(a):
    cb = Calib()
    ng, detect = Nguon(a), tao_detector()
    tr, lan, het = [], [], False
    print(f"Dan phang ID {ID_VANTOC} len bang, cho bang chay DEU. Moi lan marker di qua het khung hinh\n"
          "la 1 lan do, du 3 lan thi tu luu. s = luu luon so lan da co | q = thoat")
    while len(lan) < 3 and not het:
        img, t = ng.doc()
        if img is None:
            het = True
        else:
            kiem_co_anh(img, cb.d)
            m, trung = tim_marker(img, detect)
            if ID_VANTOC in m:
                tr.append((t, *cb.pixel_sang_bang(*tam_marker(m[ID_VANTOC]))))
            tt = [f"Da do {len(lan)}/3   s=luu  q=thoat"]
            if ID_VANTOC in trung:
                tt.append(f"ID {ID_VANTOC} bi TRUNG: che marker thua lai")
            chu(img, tt)
            cv2.imshow("calib", img)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                ng.dong(); return
            het = k == ord("s")
        if tr and (het or t - tr[-1][0] > 0.5):  # marker da ra khoi khung hinh
            di = math.dist(tr[0][1:], tr[-1][1:])
            if len(tr) >= 6 and di > 50:
                v, lech = khop_van_toc(tr)
                if lech > 5:
                    print(f"Bo qua: chuyen dong khong deu (lech {lech:.1f} mm)")
                else:
                    lan.append(v)
                    print(f"Lan {len(lan)}: vx={v[0]:.1f} vy={v[1]:.1f} mm/s "
                          f"({len(tr)} khung hinh, lech {lech:.1f} mm)")
            else:
                print(f"Bo qua: chi thay {len(tr)} khung hinh, di {di:.0f} mm")
            tr = []
    ng.dong()
    if not lan:
        print("Chua do duoc lan nao, khong luu"); return
    v = np.mean(lan, 0)
    toc = float(np.linalg.norm(v))
    lech = max(float(np.linalg.norm(x - v)) for x in lan)
    print(f"Trung binh: vx={v[0]:.1f} vy={v[1]:.1f} => {toc:.1f} mm/s, "
          f"lech giua cac lan {lech:.1f} mm/s, huong chay lech truc X "
          f"{math.degrees(math.atan2(v[1], v[0])):.1f} do")
    if lech > 0.05 * toc:
        print("CANH BAO: cac lan lech nhau > 5%, nen do lai")
    cb.d["v"] = v.tolist()
    luu(cb.d)


LENH = ["bang", "kiemtra", "vantoc"]


def chon_lenh():
    """Chay khong kem lenh (vd bam F5 / Run trong VS Code) -> hien menu de chon."""
    print("Chon lenh:\n  1. bang     - calib pixel -> mm (bang dung yen, dat ID 0-3)\n"
          "  2. kiemtra  - click chuot kiem tra toa do\n  3. vantoc   - do van toc bang (ID 5)")
    try:
        s = input("Nhap so hoac ten lenh [Enter = bang]: ").strip().lower()
    except EOFError:
        s = ""
    if s in ("", "1"):
        return "bang"
    if s.isdigit() and 1 <= int(s) <= len(LENH):
        return LENH[int(s) - 1]
    if s in LENH:
        return s
    sys.exit(f"Lenh khong hop le: {s!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Calib bang tai")
    ap.add_argument("lenh", nargs="?", choices=LENH, help="bo trong -> hien menu de chon")
    ap.add_argument("--cam", type=int, default=CAM)
    ap.add_argument("--src", help="file video thay cho camera")
    a = ap.parse_args()
    a.lenh = a.lenh or chon_lenh()
    try:
        {"bang": lenh_bang,
         "kiemtra": lenh_kiemtra, "vantoc": lenh_vantoc}[a.lenh](a)
    except RuntimeError as e:
        sys.exit(str(e))
