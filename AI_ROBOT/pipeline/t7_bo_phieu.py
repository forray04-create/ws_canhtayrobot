"""Tầng 7: bỏ phiếu theo thời gian, lấy nhãn chiếm đa số qua N khung hình."""
from collections import Counter, deque


class BoPhieu:
    def __init__(self, n=15):
        self.ds = deque(maxlen=n)

    def them(self, nhan):
        self.ds.append(nhan)

    @property
    def nhan(self):
        return Counter(self.ds).most_common(1)[0][0] if self.ds else None
