"""Tầng 6: Kalman filter vận tốc không đổi + thuật toán Hungarian ghép ID."""
import numpy as np

from t7_bo_phieu import BoPhieu
from t9_hinh_dang import HinhDang


def hungarian(chi_phi):
    """Ghép hàng-cột có tổng chi phí nhỏ nhất, O(n^3). Trả về list (hàng, cột)."""
    C = np.asarray(chi_phi, float)
    if C.size == 0:
        return []
    dao = C.shape[0] > C.shape[1]
    if dao:
        C = C.T
    n, m = C.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, truoc = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv = np.full(m + 1, np.inf)
        dung = np.zeros(m + 1, bool)
        while True:
            dung[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1] - u[i0] - v[1:]
            tot = ~dung[1:] & (cur < minv[1:])
            minv[1:][tot] = cur[tot]
            truoc[1:][tot] = j0
            j1 = int(np.where(dung, np.inf, minv).argmin())
            delta = minv[j1]
            u[p[dung]] += delta
            v[dung] -= delta
            minv[~dung] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:                       # lật đường tăng
            p[j0] = p[truoc[j0]]
            j0 = truoc[j0]
    cap = [(p[j] - 1, j - 1) for j in range(1, m + 1) if p[j]]
    return [(b, a) for a, b in cap] if dao else cap


class Vat:
    """Một vật đang theo dõi. Trạng thái [cx, cy, vx, vy], đơn vị pixel/khung hình."""

    H = np.eye(2, 4)

    def __init__(self, so, box, van_toc):
        x, y, w, h = box
        self.id, self.wh, self.mat, self.thay = so, (w, h), 0, 1
        self.s = np.array([x + w / 2, y + h / 2, *van_toc], float)
        self.P = np.diag([10.0, 10.0, 100.0, 100.0])
        self.phieu = BoPhieu()
        self.p = 0.0                    # xác suất tầng 5 ở lần thấy gần nhất
        self.hinh = HinhDang()          # tầng 9: kích thước + góc

    def du_doan(self):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = 1
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + np.diag([1.0, 1.0, 0.25, 0.25])

    def tam_day_du(self, box):
        """Tâm của CẢ vật. Nếu khung bị hụt (che một phần) thì neo theo mép còn thấy."""
        tam = []
        for truc in (0, 1):
            dau, dai, cu = box[truc], box[truc + 2], self.wh[truc]
            if dai >= 0.8 * cu:
                tam.append(dau + dai / 2)
                continue
            # mép nào gần mép dự đoán hơn là mép thật, mép kia là chỗ bị che
            lech_dau = abs(dau - (self.s[truc] - cu / 2))
            lech_cuoi = abs(dau + dai - (self.s[truc] + cu / 2))
            tam.append(dau + cu / 2 if lech_dau <= lech_cuoi else dau + dai - cu / 2)
        return np.array(tam)

    def khac_hinh(self, box):
        """0 = cùng kích thước, rộng và cao; càng lớn càng khác."""
        return abs(np.log(box[2] / max(self.wh[0], 1))) + abs(np.log(box[3] / max(self.wh[1], 1)))

    def du_bao(self, so_khung=15):
        """Vị trí tâm sau so_khung khung hình nữa."""
        return self.s[:2] + self.s[2:] * so_khung

    @property
    def huong(self):
        vx, vy = self.s[2:]
        if np.hypot(vx, vy) < 0.5:
            return "dung"
        if abs(vx) > abs(vy):
            return "phai" if vx > 0 else "trai"
        return "xuong" if vy > 0 else "len"

    def cap_nhat(self, box):
        x, y, w, h = box
        moi = self.thay < 3                     # mới thấy: chưa tin kích thước cũ
        z = np.array([x + w / 2, y + h / 2]) if moi else self.tam_day_du(box)
        giong = moi or self.khac_hinh(box) < 0.4
        S = self.H @ self.P @ self.H.T + np.eye(2) * 4.0
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (z - self.H @ self.s)
        self.P = (np.eye(4) - K @ self.H) @ self.P
        if giong:                               # khung méo (bị che) không làm đổi hình vật
            self.wh = (0.7 * self.wh[0] + 0.3 * w, 0.7 * self.wh[1] + 0.3 * h)
        self.mat, self.thay = 0, self.thay + 1

    @property
    def box(self):
        w, h = self.wh
        return (int(self.s[0] - w / 2), int(self.s[1] - h / 2), int(w), int(h))


CONG = 60
CAP_NHAT, BO_QUA, BI_CHE, XOA = 0, 1, 2, 3      # 4 hành động theo bài C-DRL


def trang_thai(t, box, p, co_tay, ds, khung):
    """Trạng thái của một agent: bản thân nó + vật hàng xóm gần nhất (hợp tác)."""
    co = lech = ty_le = 0.0
    if box is not None:
        co = 1.0
        lech = np.hypot(t.s[0] - box[0] - box[2] / 2, t.s[1] - box[1] - box[3] / 2) / CONG
        ty_le = np.log(max(box[2] * box[3], 1) / max(t.wh[0] * t.wh[1], 1))
    else:
        p = 0.0
    gan, ke_mat, ke_lech = 2.0, 0.0, 2.0
    ke = [o for o in ds if o is not t and o.thay >= 3]
    if ke:
        o = min(ke, key=lambda o: np.hypot(*(o.s[:2] - t.s[:2])))
        co_vua = max((t.wh[0] + t.wh[1] + o.wh[0] + o.wh[1]) / 4, 1)
        gan = min(np.hypot(*(o.s[:2] - t.s[:2])) / co_vua, 2.0)
        ke_mat = min(o.mat / 45, 1.0)
        if box is not None:      # khung này có nằm gần hàng xóm hơn không
            ke_lech = min(np.hypot(o.s[0] - box[0] - box[2] / 2,
                                   o.s[1] - box[1] - box[3] / 2) / CONG, 2.0)
    return np.array([co, lech, ty_le, abs(ty_le), p, min(t.mat / 45, 1.0), float(co_tay),
                     min(t.thay / 10, 1.0), gan, ke_mat, ke_lech, min(len(khung) / 5, 1.0)],
                    np.float32)


class TheoDoi:
    def __init__(self, cong=60, giu=45, tac_tu=None):
        """cong: khoảng cách ghép tối đa; giu: số khung được phép mất dấu."""
        self.cong, self.giu = cong, giu
        self.tac_tu = tac_tu          # hàm(trạng thái) -> 1 trong 4 hành động
        self.nhat_ky = []             # (id, trạng thái, hành động) của khung vừa rồi
        self.ds, self.so = [], 1

    def cap_nhat(self, khung, kich_thuoc, co_tay=False, xs=None):
        """khung: [(x, y, w, h)]. co_tay: đang có cánh tay thì giữ vật lâu hơn."""
        for t in self.ds:
            t.du_doan()
        C = np.array([[np.hypot(t.s[0] - (b[0] + b[2] / 2), t.s[1] - (b[1] + b[3] / 2))
                       for b in khung] for t in self.ds]).reshape(len(self.ds), len(khung))
        # Chi phí ghép = khoảng cách tới tâm DỰ ĐOÁN + độ khác hình dạng
        hinh = np.array([[t.khac_hinh(b) for b in khung] for t in self.ds]).reshape(C.shape)
        cap = [(i, j) for i, j in hungarian(np.where(C > self.cong, 1e6, C + 25 * hinh))
               if C[i, j] <= self.cong]
        ghep, xoa = dict(cap), set()
        da_k = set(ghep.values())
        # Mọi agent quan sát CÙNG một thời điểm rồi mới hành động
        quyet = []
        self.nhat_ky = []
        for i, t in enumerate(self.ds):
            j = ghep.get(i)
            box = None if j is None else khung[j]
            a = CAP_NHAT
            if self.tac_tu and t.thay >= 3:
                p = 0.0 if j is None else (1.0 if xs is None else xs[j])
                s = trang_thai(t, box, p, co_tay, self.ds, khung)
                a = self.tac_tu(s)
                self.nhat_ky.append((t.id, s, a))
            quyet.append((t, box, a))
        for t, box, a in quyet:
            if a == XOA:
                xoa.add(t.id)
            elif a == CAP_NHAT and box is not None:
                t.cap_nhat(box)
            else:                         # bị che: được giữ lâu hơn bỏ qua
                t.mat += 0.25 if a == BI_CHE else 1

        # Vật mới thừa hưởng vận tốc băng tải ước lượng từ các vật khác
        van = [t.s[2:] for t in self.ds if t.thay > 5 and t.mat == 0]
        v0 = np.median(van, axis=0) if van else (0.0, 0.0)
        for j, b in enumerate(khung):
            if j not in da_k:
                self.ds.append(Vat(self.so, b, v0))
                self.so += 1

        cao, rong = kich_thuoc
        gioi_han = self.giu * (4 if co_tay else 1)
        self.ds = [t for t in self.ds
                   if t.id not in xoa and t.mat <= (gioi_han if t.thay >= 3 else 2)
                   and -20 < t.s[0] < rong + 20 and -20 < t.s[1] < cao + 20]
        return self.ds
