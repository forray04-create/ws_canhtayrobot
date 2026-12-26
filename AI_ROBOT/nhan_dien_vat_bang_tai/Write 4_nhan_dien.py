"""Nhận diện trực tiếp (bước 10-11): đóng khung, tâm, mũi tên vị trí sau 1 giây.

Chạy: python "Write 4_nhan_dien.py"   (--cam 0 hoặc --video file.mp4 nếu cần)
g: chọn lại đế robot | r: khoanh lại vùng băng tải | q: thoát

Xếp vật vào thùng giả lập (xem xep_thung.py):
t: khoanh THÙNG 100x100x10 mm trên bàn | p: khoanh VÙNG GẮP trên băng tải
Xếp 3D nhiều tầng theo kiểu PCT (bài báo arXiv 2504.04421): vị trí ứng viên + kiểm tra ổn định + mô phỏng thử
Lấy vật trong vùng gắp ra (mất nhận diện) -> tự ghi đúng vào vị trí tối ưu đã hiện | hết chỗ 3D -> báo THÙNG ĐẦY
d: ghi tay | u: bỏ vật vừa ghi | c: xóa hết vật trong thùng | l: in danh sách vật trong thùng
Cửa sổ mô phỏng 3D thùng (mo_phong_3d.py) tự mở cùng lúc | 3: mở lại nếu lỡ đóng | --khong_3d: không mở

Calib băng tải (calib_bang_tai.py bang / vantoc) có rồi thì tự dùng: toạ độ vật theo hệ trục băng tải (mm),
ĐIỂM GẮP (dấu x tím) = vị trí vật sau --t_gap giây (mặc định 1.0) + độ trễ xử lý, kèm toạ độ so với gốc robot.
Tâm + góc xoay vật tính từ 4 góc khung đã đổi sang mm; ghi liên tục vào vat_bang_tai_live.json cho robot đọc.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

THU_MUC = Path(__file__).resolve().parent      # thư mục nhan_dien_vat_bang_tai
BASE = THU_MUC.parent                           # thư mục AI_ROBOT (dữ liệu, mô hình, module dùng chung)
sys.path.insert(0, str(BASE / "pipeline"))
from t6_tracking import TheoDoi          # noqa: E402  (Kalman + Hungarian tự viết)
sys.path.insert(0, str(BASE))
import robot_chuyen_dong                 # noqa: E402  (gốc, đầu robot, toạ độ so với gốc)
import hieu_chuan                        # noqa: E402  (pixel -> mm)
sys.path.insert(0, str(THU_MUC))
import xep_thung                         # noqa: E402  (thùng giả lập + vị trí xếp tối ưu)
import calib_bang_tai                    # noqa: E402  (calib băng tải bằng ArUco ID 0-3 + vận tốc băng)

spec = importlib.util.spec_from_file_location("w3", THU_MUC / "Write 3_train.py")
w3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w3)

FILE_VUNG = BASE / "dataset" / "train_data" / "vung.json"    # vùng đã dùng lúc chụp
WIN = "Nhan dien"
DU_DOAN = 0.5          # giây
DUNG_YEN = 15          # chậm hơn (pixel/giây) thì coi là đứng yên


def kich_thuoc_vat(goc4, hc):
    """4 góc khung xoay (pixel trên khung hình gốc) -> (dài, rộng, đơn vị). Có hiệu chuẩn thì ra mm."""
    if hc and "H" in hc:
        p, dv = np.array([hieu_chuan.pixel_sang_mm(float(qx), float(qy), hc) for qx, qy in goc4]), "mm"
    else:
        p, dv = np.asarray(goc4, float), "px"
    a, b = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])
    return max(a, b), min(a, b), dv


def ve(view, vats, ds_track, fps, goc):
    """goc: (x, y) của vùng băng tải trên ảnh đang vẽ. Trả [(id, tâm trên ảnh đang vẽ)]."""
    gx, gy = goc
    thay = []
    for t in ds_track:
        d = next((d for d in vats if np.hypot(d["tam"][0] - t.s[0], d["tam"][1] - t.s[1]) < 25), None)
        # Chỉ vẽ vật đang THẤY THẬT và đã thấy đủ 3 khung: không có khung dự đoán
        if d is None or t.mat != 0 or t.thay < 3:
            continue
        mau = (0, 255, 0)
        tam = (int(gx + t.s[0]), int(gy + t.s[1]))
        cv2.polylines(view, [d["goc4"] + (gx, gy)], True, mau, 2)   # khung xoay ôm sát
        chu = f"#{t.id} {d['tin_cay']:.0%}"
        if d.get("kt"):
            chu += f"  {d['kt'][0]:.0f}x{d['kt'][1]:.0f}{d['kt'][2]}"
        if d.get("loai"):
            chu += f" = HOP {d['loai']}"
        cv2.circle(view, tam, 4, (0, 0, 255), -1)
        vx, vy = t.s[2:] * fps                                    # pixel / giây
        if np.hypot(vx, vy) >= DUNG_YEN and t.thay > 3:
            toi = (int(tam[0] + vx * DU_DOAN), int(tam[1] + vy * DU_DOAN))
            cv2.arrowedLine(view, tam, toi, (0, 0, 255), 2, tipLength=0.2)
        cv2.putText(view, chu, (tam[0] - 30, tam[1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mau, 1)
        thay.append((t.id, (t.s[0] + gx, t.s[1] + gy), d.get("kt"), d["goc4"] + (gx, gy)))
    return thay


def do_vat(goc4, hc):
    """4 góc khung xoay (pixel khung gốc) -> tâm (mm), góc cạnh dài so với trục X băng (độ, -90..90),
    dài, rộng (mm). Tâm = giao 2 đường chéo SAU khi đổi sang mm: đúng cả khi camera nhìn nghiêng."""
    m = np.array([hieu_chuan.pixel_sang_mm(float(u), float(v), hc) for u, v in goc4], float)
    tam = calib_bang_tai.tam_marker(m)
    a, b = m[1] - m[0], m[2] - m[1]
    dai = a if np.linalg.norm(a) >= np.linalg.norm(b) else b
    goc = np.degrees(np.arctan2(dai[1], dai[0]))
    goc = (goc + 90) % 180 - 90                  # hộp đối xứng: 0 và 180 độ là một
    return tam, float(goc), max(np.linalg.norm(a), np.linalg.norm(b)), min(np.linalg.norm(a), np.linalg.norm(b))


FILE_LIVE = THU_MUC / "vat_bang_tai_live.json"


_live = {"cu": None, "luc": 0.0}


def ghi_live(ds):
    """Ghi toạ độ vật cho chương trình robot đọc (ghi file tạm rồi đổi tên: không bao giờ đọc phải file dở).
    Chỉ ghi khi dữ liệu đổi, tối đa 10 lần/giây. Windows: file đang bị mở (OneDrive, VS Code, robot đang
    đọc) thì đổi tên bị từ chối -> bỏ qua khung này, khung sau ghi lại, không làm dừng nhận diện."""
    bay_gio = time.time()
    if ds == _live["cu"] or bay_gio - _live["luc"] < 0.1:
        return
    tam = FILE_LIVE.with_suffix(".tmp")
    try:
        tam.write_text(json.dumps({"t": bay_gio, "vat": ds}, ensure_ascii=False, indent=1), encoding="utf-8")
        tam.replace(FILE_LIVE)
    except OSError:
        return
    _live.update(cu=ds, luc=bay_gio)


def nap_calib():
    """Ưu tiên calib_bang_tai.json (ArUco ID 0-3 trên băng); chưa có thì dùng hieu_chuan.json cũ.
    Trả (Calib hoặc None, dict hiệu chuẩn dạng hieu_chuan)."""
    try:
        cb = calib_bang_tai.Calib()
    except RuntimeError:
        print("Chưa có calib_bang_tai.json -> dùng hieu_chuan.json cũ (chạy: python calib_bang_tai.py bang)")
        return None, hieu_chuan.doc_hc()
    v = cb.d.get("v")
    print("Dùng calib băng tải (calib_bang_tai.json): gốc = tâm ID0, X: ID0->ID1, Y: phía ID2-ID3"
          + (f" | vận tốc băng {np.hypot(*v):.1f} mm/s" if v else " | CHƯA đo vận tốc (python calib_bang_tai.py vantoc)"))
    return cb, cb.hc()


def bang_toa_do(view, robot, vat_full, cb=None, hc=None, t_gap=0.0, tre=0.0, goc_px=None):
    """Góc dưới-trái: toạ độ ĐẦU robot và từng vật.
    Có calib băng tải: toạ độ trên băng (mm) + ĐIỂM GẮP = vị trí vật sau t_gap giây (+ độ trễ xử lý ảnh),
    vẽ dấu x tím lên ảnh; có gốc robot thì đổi điểm gắp sang toạ độ so với gốc robot.
    goc_px: {id: 4 góc khung xoay pixel} -> tâm + góc xoay tính chính xác trong mm, ghi vat_bang_tai_live.json."""
    dong, goc_px = [], goc_px or {}
    td = robot_chuyen_dong.so_voi_goc(robot, robot.dau) if robot else None
    if cb is not None:
        v = cb.d.get("v")
        goc = (np.array(hieu_chuan.pixel_sang_mm(*robot.tam, hc))
               if robot is not None and robot.tam is not None else None)
        dong.append("He truc BANG TAI (mm): goc = tam ID0 | X: ID0->ID1 | Y: phia ID2-ID3")
        dong.append(f"Bang chay {np.hypot(*v):.1f} mm/s | GAP = vi tri sau {t_gap:.2f}s + tre {tre * 1000:.0f}ms"
                    if v else "Chua do van toc bang (calib_bang_tai.py vantoc): GAP = vi tri hien tai")
        if goc is None:
            dong.append("Chua chon GOC robot (bam g) -> chua co toa do so voi robot")
        else:
            dong.append(f"Goc robot tren bang: ({goc[0]:.1f}, {goc[1]:.1f})"
                        + (f" | DAU robot so voi goc: ({td[0]:.1f}, {td[1]:.1f})" if td else ""))
        live = []
        for i, p, kt in vat_full:
            if i in goc_px:                      # tâm, góc từ 4 góc khung đổi sang mm
                hien, xoay, dai, rong = do_vat(goc_px[i], hc)
            else:
                hien, xoay, dai, rong = np.array(hieu_chuan.pixel_sang_mm(*p, hc)), None, None, None
            gap = hien + np.array(v) * (t_gap + tre) if v else hien
            s = f"Vat #{i:<3}: X={hien[0]:6.1f} Y={hien[1]:6.1f}" + (f" goc {xoay:5.1f}" if xoay is not None else "")
            s += f" -> GAP ({gap[0]:6.1f},{gap[1]:6.1f})"
            if goc is not None:
                s += f" | so voi robot ({gap[0] - goc[0]:6.1f},{gap[1] - goc[1]:6.1f})"
            dong.append(s)
            live.append({"id": int(i), "x": round(float(hien[0]), 1), "y": round(float(hien[1]), 1),
                         "goc_do": None if xoay is None else round(xoay, 1),
                         "dai": None if dai is None else round(float(dai), 1),
                         "rong": None if rong is None else round(float(rong), 1),
                         "loai": xep_thung.khop_loai(dai, rong) if dai else None,
                         "gap_x": round(float(gap[0]), 1), "gap_y": round(float(gap[1]), 1),
                         "so_voi_robot": None if goc is None else
                         [round(float(gap[0] - goc[0]), 1), round(float(gap[1] - goc[1]), 1)]})
            c = tuple(int(round(float(z))) for z in cb.bang_sang_pixel(*hien))
            cv2.putText(view, f"({hien[0]:.0f},{hien[1]:.0f})mm", (c[0] - 40, c[1] + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            q = tuple(int(round(float(c))) for c in cb.bang_sang_pixel(*gap))
            cv2.line(view, (int(p[0]), int(p[1])), q, (255, 0, 255), 1)
            cv2.drawMarker(view, q, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2)
            cv2.putText(view, f"GAP #{i}", (q[0] + 8, q[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
        ghi_live(live)
    elif robot is None or robot.tam is None:
        dong.append("Chua chon GOC robot (bam g)")
    else:
        dv = td[2] if td else ("mm" if robot.hc and "H" in robot.hc else "px")
        dong.append(f"Goc (0,0) | x: sang phai, y: xuong duoi | don vi: {dv}")
        dong.append(f"DAU robot : x={td[0]:7.1f}  y={td[1]:7.1f}" if td else "DAU robot : khong thay")
        for i, p, kt in vat_full:
            v = robot_chuyen_dong.so_voi_goc(robot, p)
            dong.append(f"Vat #{i:<4}: x={v[0]:7.1f}  y={v[1]:7.1f}"
                        + (f" | dai {kt[0]:.1f} x rong {kt[1]:.1f} {kt[2]}" if kt else ""))
    y0 = view.shape[0] - 12 - 26 * len(dong)
    rong = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for s in dong) + 16
    cv2.rectangle(view, (0, y0 - 22), (max(rong, 650), view.shape[0]), (0, 0, 0), -1)
    for k, s in enumerate(dong):
        cv2.putText(view, s, (8, y0 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def bang_xep(view, dong):
    """Góc trên-phải: thông tin thùng và vị trí xếp."""
    if not dong:
        return
    rong = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for s in dong) + 16
    x0 = view.shape[1] - rong
    cv2.rectangle(view, (x0, 0), (view.shape[1], 12 + 24 * len(dong)), (0, 0, 0), -1)
    for k, s in enumerate(dong):
        cv2.putText(view, s, (x0 + 8, 26 + 24 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=1)
    ap.add_argument("--video")
    ap.add_argument("--khong_3d", action="store_true", help="không mở cửa sổ mô phỏng 3D")
    ap.add_argument("--t_gap", type=float, default=1.0,
                    help="giây từ lúc chụp ảnh tới lúc đầu hút chạm vật (robot di chuyển + hạ xuống)")
    args = ap.parse_args()
    mang = w3.w2.nap_mang()               # nhận cả mô hình cũ 3 lớp lẫn mới 4 lớp
    tt = json.loads(w3.FILE_TT.read_text())

    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cap.read()
    t_chup = time.time()                   # lúc chụp khung hình (để tính độ trễ cho điểm gắp)
    if not ok:
        raise SystemExit("Không mở được camera/video.")
    vung = json.loads(FILE_VUNG.read_text())
    td, fps, truoc = TheoDoi(), 15.0, time.time()
    cb, hc = nap_calib()                   # pixel -> mm: calib băng tải mới, hoặc hieu_chuan.json cũ
    if cb is not None and cb.d.get("size") and cb.d["size"] != [frame.shape[1], frame.shape[0]]:
        raise SystemExit(f"Ảnh đang {frame.shape[1]}x{frame.shape[0]} nhưng lúc calib là {cb.d['size']}: "
                         "phải dùng cùng độ phân giải, hoặc calib lại.")
    xt = xep_thung.XepThung(hc)
    xt.luu()                               # ghi trạng thái mới nhất cho mô phỏng 3D đọc

    def mo_3d():                           # chạy tiến trình riêng: không làm chậm nhận diện
        return subprocess.Popen([sys.executable, str(THU_MUC / "mo_phong_3d.py")])
    mo_phong = None if args.khong_3d else mo_3d()
    robot =robot_chuyen_dong.nap()         # None nếu chưa chọn vùng robot
    if robot:
        robot.hc = hc                      # toạ độ so với gốc robot dùng cùng bản hiệu chuẩn
    if robot and robot.de is None:
        robot_chuyen_dong.chon_de(robot, frame)   # chỉ hỏi lần đầu
    fps_video = cap.get(cv2.CAP_PROP_FPS) if args.video else 0
    try:
        while ok:
            x, y, w, h = vung
            anh = frame[y:y + h, x:x + w]
            if [w, h] != tt["kich_thuoc"]:             # đưa về đúng cỡ lúc train
                anh = cv2.resize(anh, tuple(tt["kich_thuoc"]))
            p = w3.xac_suat(mang, anh)                 # U-Net: nền / vật / viền / robot
            vats = w3.phat_hien(mang, anh, tt["nguong"], p)
            if robot:
                robot.cap_nhat(frame, vung)            # U-Net thứ 2: vị trí đầu robot
                robot.dat_robot_bang(p.argmax(0), vung, frame.shape[:2])
            doi = np.array([w / tt["kich_thuoc"][0], h / tt["kich_thuoc"][1]])
            vats = [v for v in vats if not (robot and robot.la_tay(v["goc4"] * doi + (x, y)))]
            for v in vats:                             # kích thước vật (dài x rộng) trên khung hình gốc
                v["kt"] = kich_thuoc_vat(v["goc4"] * doi + (x, y), hc)
                v["loai"] = xep_thung.khop_loai(*v["kt"][:2]) if v["kt"][2] == "mm" else None
            ds = td.cap_nhat([v["box"] for v in vats], anh.shape[:2])
            now = time.time()
            fps += 0.1 * (1 / max(now - truoc, 0.003) - fps)
            truoc = now

            view = frame.copy()
            cv2.rectangle(view, (x, y), (x + w, y + h), (255, 200, 0), 2)
            ti_le = (w / tt["kich_thuoc"][0], h / tt["kich_thuoc"][1])
            if ti_le != (1.0, 1.0):                    # vẽ trên ảnh đã đổi cỡ rồi dán lại
                lop = anh.copy()
                thay = ve(lop, vats, [t for t in ds if t.thay >= 2], fps_video or fps, (0, 0))
                view[y:y + h, x:x + w] = cv2.resize(lop, (w, h))
                thay = [(i, (x + cx * ti_le[0], y + cy * ti_le[1]), kt, g * ti_le + (x, y))
                        for i, (cx, cy), kt, g in thay]
            else:
                thay = ve(view, vats, [t for t in ds if t.thay >= 2], fps_video or fps, (x, y))
            vat_full = [(i, p, kt) for i, p, kt, _ in thay]
            goc_px = {i: g for i, _, _, g in thay}      # 4 góc khung xoay trên khung gốc
            if robot:
                robot_chuyen_dong.ve(view, robot)
            bang_toa_do(view, robot, vat_full, cb, hc, args.t_gap, time.time() - t_chup, goc_px)
            xt.cap_nhat(vat_full)                       # vật trong vùng gắp -> chia thùng, tìm chỗ tối ưu
            xt.xuat_live()                              # gửi vị trí tối ưu cho mô phỏng 3D
            dong_xt = xt.ve(view)
            c = xt.tam_toi_uu_px()
            if c is not None and robot:
                v = robot_chuyen_dong.so_voi_goc(robot, c)
                if v:
                    dong_xt.append(f"Diem dat toi uu so voi goc robot: x={v[0]:.1f} y={v[1]:.1f} {v[2]}")
            bang_xep(view, dong_xt)
            cv2.putText(view, f"So vat: {len(vats)}  {fps:.0f} fps", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.imshow(WIN, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("t"), ord("p")):
                ten = "Khoanh THUNG tren ban roi ENTER" if key == ord("t") else "Khoanh VUNG GAP roi ENTER"
                r = cv2.selectROI(ten, frame, showCrosshair=False)
                cv2.destroyWindow(ten)
                if r[2] and r[3]:
                    (xt.dat_thung if key == ord("t") else xt.dat_gap)(r)
            if key == ord("d") and not xt.dat():
                print("Không đặt được: chưa có vật trong vùng gắp hoặc thùng đã đầy.")
            if key == ord("u"):
                xt.bo_cuoi()
            if key == ord("c"):
                xt.xoa_het()
            if key == ord("l") and xt.kich:
                xt.in_danh_sach()
            if key == ord("3") and (mo_phong is None or mo_phong.poll() is not None):
                mo_phong = mo_3d()
            if key == ord("g") and robot:
                robot_chuyen_dong.chon_de(robot, frame)
            if key == ord("r"):
                r = cv2.selectROI("Khoanh vung roi ENTER", frame, showCrosshair=False)
                cv2.destroyWindow("Khoanh vung roi ENTER")
                if r[2] and r[3]:
                    vung, td = [int(v) for v in r], TheoDoi()
            ok, frame = cap.read()
            t_chup = time.time()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if mo_phong is not None and mo_phong.poll() is None:
            mo_phong.terminate()                       # tắt luôn cửa sổ 3D


if __name__ == "__main__":
    main()
