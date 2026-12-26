"""Adds pictures of the new part, with their labels, to the training data of the AI_ROBOT project."""
import json
import time
from pathlib import Path

import cv2

from vision.top_face import TopFace


class TrainingSet:
    """Same files as the pictures that are there already: co_vat/<name>.jpg = the belt area of the raw camera
    frame, mask/<name>.png = its label. Existing files are never changed."""
    GOAL = 300
    PREFIX = "co_vat_moi_"  # sorts after the older co_vat_2026... pictures
    LIGHT, CHANGED = 25, 0.005  # the training program drops a picture when fewer pixels than this changed

    def __init__(self, ai_dir: Path):
        self.folder = ai_dir / "dataset" / "train_data"
        self.pictures, self.masks = self.folder / "co_vat", self.folder / "mask"
        old = sorted(self.pictures.glob(self.PREFIX + "*.jpg"))
        self.count = len(old)
        self.last = self.small(cv2.imread(str(old[-1]))) if old else None

    @staticmethod
    def small(image):
        return None if image is None else cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25)

    def add(self, frame) -> int:
        """frame: full camera frame. Returns the number of labelled parts.
        ValueError with the reason when the picture is not useful, OSError when it cannot be written."""
        if not self.pictures.is_dir() or not self.masks.is_dir():
            raise OSError(f"không thấy thư mục dữ liệu {self.folder}")
        x, y, w, h = (int(v) for v in json.loads((self.folder / "vung.json").read_text()))
        image = frame[y:y + h, x:x + w].copy()
        if image.shape[:2] != (h, w):
            raise ValueError("vùng băng tải nằm ngoài ảnh camera")
        small = self.small(image)
        if self.last is not None and self.last.shape == small.shape \
                and (cv2.absdiff(small, self.last) > self.LIGHT).mean() < self.CHANGED:
            raise ValueError("ảnh gần giống ảnh trước, hãy dời hoặc xoay vật")
        mask, faces, problem = TopFace(image).label()
        if problem:
            raise ValueError(problem)
        name = f"{self.PREFIX}{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**9:09d}"
        label, picture = self.masks / f"{name}.png", self.pictures / f"{name}.jpg"
        if not cv2.imwrite(str(label), mask):  # the label first: a picture never stays without one
            raise OSError(f"không ghi được {label}")
        if not cv2.imwrite(str(picture), image):
            label.unlink(missing_ok=True)
            raise OSError(f"không ghi được {picture}")
        self.count, self.last = self.count + 1, small
        return len(faces)
