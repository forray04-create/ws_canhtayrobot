"""Mô phỏng 3D thùng xếp hộp - chạy song song với "Write 4_nhan_dien.py".

Tự mở khi chạy file 4 (hoặc chạy riêng: python mo_phong_3d.py để xem thùng đã lưu).
Đọc xep_thung.json (vật đã đặt) và xep_thung_live.json (vị trí tối ưu cho vật đang gắp),
cập nhật mỗi 0.3 giây, chỉ vẽ lại khi có thay đổi.

- Hộp đã đặt: khối màu theo loại (A, B, C, D, E, F) ở đúng tầng, ghi tên loại + số thứ tự (+ T2, T3.. nếu tầng trên).
- Khối XANH (đặc): vị trí tối ưu cho vật đang ở vùng gắp (khối CAM: vật đang mất nhận diện, vẫn giữ chỗ).
- Thùng đầy: viền thùng chuyển ĐỎ.
Chuột: kéo để xoay, cuộn để phóng to.
Phím: z = bật/tắt phóng chiều cao x4 (mặc định bật cho dễ thấy tầng) | r = về góc nhìn mặc định
      t = nhìn từ trên xuống (giống camera)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import Patch                              # noqa: E402
from mpl_toolkits.mplot3d import proj3d                           # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection          # noqa: E402

THU_MUC = Path(__file__).resolve().parent
FILE = THU_MUC / "xep_thung.json"
FILE_LIVE = THU_MUC / "xep_thung_live.json"
CHU_KY = 0.3
MAU = {"A": "#4e79a7", "B": "#f28e2b", "C": "#59a14f", "D": "#e15759", "E": "#b07aa1", "F": "#edc948",
       None: "#9c9c9c"}
GOC_NHIN = (35, -60)


def doc_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def mat_hop(x, y, z, dx, dy, dz):
    """6 mặt của khối hộp chữ nhật."""
    p = [(x, y, z), (x + dx, y, z), (x + dx, y + dy, z), (x, y + dy, z),
         (x, y, z + dz), (x + dx, y, z + dz), (x + dx, y + dy, z + dz), (x, y + dy, z + dz)]
    return [[p[0], p[1], p[2], p[3]], [p[4], p[5], p[6], p[7]], [p[0], p[1], p[5], p[4]],
            [p[2], p[3], p[7], p[6]], [p[1], p[2], p[6], p[5]], [p[0], p[3], p[7], p[4]]]


class MoPhong:
    def __init__(self):
        self.fig = plt.figure("Mo phong thung 3D", figsize=(8, 7))
        self.ax = self.fig.add_subplot(projection="3d")
        self.ax.view_init(*GOC_NHIN)
        self.phong_z = 4                    # mặc định phóng chiều cao x4 để thấy rõ các tầng
        self.dau = None
        self.fig.canvas.mpl_connect("key_press_event", self.phim)
        self.fig.canvas.mpl_connect("motion_notify_event", self.xoay)   # xoay chuột -> sắp lại thứ tự khối
        self.fig.canvas.mpl_connect("button_release_event", self.sap_thu_tu)

    def xoay(self, e):
        if e.button is not None and e.inaxes is self.ax:
            self.sap_thu_tu()

    def phim(self, e):
        if e.key == "z":
            self.phong_z = 4 if self.phong_z == 1 else 1
        elif e.key == "r":
            self.ax.view_init(*GOC_NHIN)
        elif e.key == "t":
            self.ax.view_init(90, -90)
        self.dau = None                     # bắt vẽ lại

    def ve(self, tt, live):
        ax = self.ax
        elev, azim = ax.elev, ax.azim
        ax.cla()
        ax.computed_zorder = False          # vẽ theo thứ tự thêm vào -> chữ luôn nằm trên khối hộp
        nhan = []                           # chữ vẽ sau cùng
        if not tt.get("kich_thung"):
            ax.set_title("Chua khoanh THUNG (bam t trong cua so nhan dien)")
            self.fig.canvas.draw_idle()
            return
        L, W = tt["kich_thung"]
        H = tt.get("cao_thung", 10.0)
        day = tt.get("day", False)
        vat = tt.get("vat_trong_thung", [])

        # đáy + 4 thành thùng (trong suốt)
        ax.add_collection3d(Poly3DCollection([[(0, 0, 0), (L, 0, 0), (L, W, 0), (0, W, 0)]],
                                             facecolor="#d9d9d9", edgecolor="#555555", alpha=0.6))
        vien = "#d62728" if day else "#4a6fa5"
        tuong = [[(0, 0, 0), (L, 0, 0), (L, 0, H), (0, 0, H)], [(0, W, 0), (L, W, 0), (L, W, H), (0, W, H)],
                 [(0, 0, 0), (0, W, 0), (0, W, H), (0, 0, H)], [(L, 0, 0), (L, W, 0), (L, W, H), (L, 0, H)]]
        ax.add_collection3d(Poly3DCollection(tuong, facecolor="#8fb3d9", edgecolor=vien,
                                             linewidths=2.5 if day else 1.2, alpha=0.08))

        # Mỗi khối ĐẶC là 1 Poly3DCollection; thứ tự vẽ xa -> gần tính theo TỪNG KHỐI (sap_thu_tu),
        # tính lại mỗi lần xoay chuột nên khối che nhau luôn đúng.
        self.khoi = []

        def them_khoi(x, y, z, w, h, dz, mau, vien, day_net):
            pc = Poly3DCollection(mat_hop(x, y, z, w, h, dz), facecolor=mau, edgecolor=vien,
                                  linewidths=day_net, alpha=1.0)
            ax.add_collection3d(pc)
            self.khoi.append(((x, y, z), (x + w, y + h, z + dz), pc))

        # hộp đã đặt
        the_tich, tang_max = 0.0, 0
        for v in vat:
            x, y, w, h = v["x_mm"], v["y_mm"], v["rong_dat_mm"], v["cao_dat_mm"]
            z, dz = v.get("z_mm", 0.0), v.get("cao_mm") or 2.0
            tang = v.get("tang", 1)
            tang_max = max(tang_max, tang)
            the_tich += w * h * dz
            them_khoi(x, y, z, w, h, dz, MAU.get(v.get("loai"), MAU[None]), "black", 0.6)
            nhan.append((x + w / 2, y + h / 2, z + dz + 0.3, f"{v.get('loai') or '?'}{v['stt']}"
                         + (f" T{tang}" if tang > 1 else ""), "black", 9))

        # vị trí tối ưu cho vật đang gắp: xanh lá; cam = vật đang mất nhận diện, vẫn giữ vị trí
        g = (live or {}).get("goi_y")
        if g:
            x, y, w, h, dz = g["x_mm"], g["y_mm"], g["rong_dat_mm"], g["cao_dat_mm"], g["cao_mm"]
            z = g.get("z_mm", 0.0)
            mat_nd = g.get("mat_nhan_dien")
            them_khoi(x, y, z, w, h, dz, "#ffa726" if mat_nd else "#00e676", "#e65100" if mat_nd else "#00a152", 2)
            nhan.append((x + w / 2, y + h / 2, z + dz + 1.2, f"TOI UU: {g.get('loai') or '?'} T{g.get('tang', 1)}",
                         "#e65100" if mat_nd else "#00a152", 10))

        for x, y, z, s, mau, co in nhan:
            ax.text(x, y, z, s, ha="center", va="bottom", color=mau, fontsize=co, fontweight="bold", zorder=10000,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))

        dien_tich = tt.get("lap_day_phan_tram", 0.0)
        the_tich = 100 * the_tich / (L * W * H)
        dong2 = ("THUNG DAY - khong con cho cho cac hop con lai" if day else
                 "Vat dang gap: KHONG CON CHO" if (live or {}).get("khong_con_cho") else
                 f"MAT NHAN DIEN hop {g.get('loai') or '?'} - giu vi tri toi uu (khoi cam)" if g and g.get("mat_nhan_dien") else
                 f"Dang gap: hop {g.get('loai') or '?'} -> tang {g.get('tang', 1)}, khoi xanh" if g else
                 "Cho vat vao vung gap...")
        ax.set_title(f"Thung {L:.0f}x{W:.0f}x{H:.0f} mm | {len(vat)} hop, {tang_max} tang | "
                     f"phu day {dien_tich:.0f}% | the tich {the_tich:.0f}%\n{dong2}",
                     color="#d62728" if day else "black")
        ax.set_xlim(0, L)
        ax.set_ylim(W, 0)                    # y hướng xuống như trên ảnh camera
        ax.set_zlim(0, H)
        ax.set_box_aspect((L, W, H * self.phong_z))
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)" + (" x4" if self.phong_z > 1 else ""))
        ax.legend(handles=[Patch(color=MAU[t], label=t) for t in "ABCDEF"] +
                  [Patch(color="#00e676", label="toi uu"), Patch(color="#ffa726", label="mat nhan dien")],
                  loc="upper left", fontsize=8, ncol=7, bbox_to_anchor=(0, 1.02))
        ax.view_init(elev, azim)
        self.sap_thu_tu()
        self.fig.canvas.draw_idle()

    def sap_thu_tu(self, _=None):
        """Đặt zorder cho các khối: khối xa camera vẽ trước, gần vẽ sau.
        Hai hộp không chồng lấn luôn tách nhau theo 1 trục (z, x hoặc y): hộp nằm phía xa camera
        theo trục đó phải vẽ trước -> sắp xếp tô-pô."""
        khoi = getattr(self, "khoi", [])
        if not khoi:
            return
        M = self.ax.get_proj()

        def sau(p):                                        # độ sâu: càng lớn càng xa camera
            return proj3d.proj_transform(*p, M)[2]

        goc = sau((0, 0, 0))
        xa_hon = [sau(tuple(1.0 if k == a else 0.0 for k in range(3))) > goc for a in range(3)]  # tăng trục a -> xa hơn?
        n = len(khoi)
        truoc = [set() for _ in range(n)]                   # truoc[j]: các khối phải vẽ trước j
        for i in range(n):
            for j in range(i + 1, n):
                (a0, a1, _), (b0, b1, _) = khoi[i], khoi[j]
                for a in (2, 0, 1):
                    if a1[a] <= b0[a] + 1e-6:              # i nằm phía nhỏ của j theo trục a
                        xa, gan = (j, i) if xa_hon[a] else (i, j)
                    elif b1[a] <= a0[a] + 1e-6:
                        xa, gan = (i, j) if xa_hon[a] else (j, i)
                    else:
                        continue
                    truoc[gan].add(xa)
                    break
        thu_tu, con = [], set(range(n))
        while con:
            san = [k for k in con if not (truoc[k] & con)]
            if not san:                                     # vòng lặp (hiếm): lấy khối xa nhất theo tâm
                san = [max(con, key=lambda k: sau([(khoi[k][0][a] + khoi[k][1][a]) / 2 for a in range(3)]))]
            for k in sorted(san, key=lambda k: -sau([(khoi[k][0][a] + khoi[k][1][a]) / 2 for a in range(3)])):
                thu_tu.append(k)
                con.discard(k)
        for z, k in enumerate(thu_tu):
            khoi[k][2].set_zorder(2 + z)

    def chay(self):
        plt.show(block=False)
        while plt.fignum_exists(self.fig.number):
            tt = doc_json(FILE)
            live = doc_json(FILE_LIVE)
            if tt is not None:
                dau = (json.dumps(tt, sort_keys=True), json.dumps(live, sort_keys=True), self.phong_z)
                if dau != self.dau:
                    self.dau = dau
                    self.ve(tt, live)
            plt.pause(CHU_KY)


if __name__ == "__main__":
    try:
        MoPhong().chay()
    except KeyboardInterrupt:
        pass
