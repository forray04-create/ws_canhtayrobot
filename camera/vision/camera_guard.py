"""Notices that the camera was pushed and brings the picture back to where it was at the calibration.

Every coordinate (belt calibration, belt/robot pairs, box centre) belongs to one position of the camera. 1 px is
about 1 mm, and a light push on the camera arm moves the picture by 5 to 40 px. Fixed things on and around the
table are compared with a reference picture; the picture is then warped, so that nothing else has to know about it."""
import cv2
import numpy as np

from common.storage import DATA_DIR, JsonFile


class CameraGuard:
    PICTURE = DATA_DIR / "camera_chuan.png"
    INFO = "camera_chuan.json"
    AREA = (300, 0, 912, 700)           # table, belt frame, button box: x0, y0, x1, y1 on the reference picture
    LOOSE = ((455, 0, 532, 720), (680, 350, 890, 520))  # belt surface, white box: they move, so they do not count
    MATCH, FIT_PX = 0.7, 2.0
    MIN_POINTS = 45                     # fewer common points = the position is not known
    LOOKS, AGREE_PX = 5, 1.5            # so many measurements in a row must agree before they are used
    CHANGE_PX = 1.0                     # smaller changes are measuring noise
    PROBES = np.array([[(480, 120), (480, 330), (720, 390), (860, 485)]], np.float32)  # suction point, belt, box

    def __init__(self, calib_id: str):
        """RuntimeError when no reference exists for this belt calibration, see save()."""
        self.used, self.looks = None, []        # homography reference -> camera picture in use; new measurements
        self.moved = False                      # pushed, new position not known yet
        picture = cv2.imread(str(self.PICTURE), cv2.IMREAD_GRAYSCALE) if self.PICTURE.exists() else None
        try:
            fits = JsonFile(self.INFO).read()["calib"] == calib_id
        except (OSError, ValueError, KeyError, TypeError):
            fits = False
        if picture is None or not fits:
            raise RuntimeError("no reference picture for this calibration")
        self.sift, self.matcher = cv2.SIFT_create(4000), cv2.BFMatcher()
        mask = np.zeros_like(picture)
        x0, y0, x1, y1 = self.AREA
        mask[y0:y1, x0:x1] = 255
        for x0, y0, x1, y1 in self.LOOSE:
            mask[y0:y1, x0:x1] = 0
        self.points, self.features = self.sift.detectAndCompute(picture, mask)

    @classmethod
    def save(cls, frame, calib_id: str):
        """The camera stands now as it did when the belt was calibrated."""
        ok, data = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("picture not encoded")
        cls.PICTURE.parent.mkdir(exist_ok=True)
        cls.PICTURE.write_bytes(data.tobytes())
        JsonFile(cls.INFO).write({"calib": calib_id})

    def measure(self, frame):
        """Homography reference -> frame, or None."""
        points, features = self.sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        if features is None or len(points) < self.MIN_POINTS:
            return None
        pairs = [m for m, n in self.matcher.knnMatch(self.features, features, k=2) if m.distance < self.MATCH * n.distance]
        if len(pairs) < self.MIN_POINTS:
            return None
        a = np.float32([self.points[m.queryIdx].pt for m in pairs])
        b = np.float32([points[m.trainIdx].pt for m in pairs])
        H, inside = cv2.findHomography(a, b, cv2.RANSAC, self.FIT_PX, maxIters=5000, confidence=0.999)
        if H is None or int(inside.sum()) < self.MIN_POINTS:
            return None
        inside = inside.ravel() > 0
        return cv2.findHomography(a[inside], b[inside], 0)[0]   # all good points together: steadier than RANSAC alone

    @classmethod
    def distance(cls, A, B) -> float:
        """Largest difference in px at the places that matter."""
        a, b = (cv2.perspectiveTransform(cls.PROBES, H) for H in (A, B))
        return float(np.linalg.norm(a - b, axis=2).max())

    def update(self, frame):
        """frame: as it came from the camera. Returns (correction or None, problem or "", correction is new)."""
        H = self.measure(frame)
        if H is None:
            self.looks = []
            lost = self.used is None or self.moved
            return self.used, "Không nhận ra vị trí camera (bị che hoặc bị dời nhiều)." if lost else "", False
        if self.used is not None and self.distance(H, self.used) < self.CHANGE_PX:
            self.looks, self.moved = [], False
            return self.used, "", False
        if self.looks and self.distance(H, self.looks[-1]) > self.AGREE_PX:
            self.looks = []
        self.looks.append(H)
        if len(self.looks) < self.LOOKS:
            self.moved = self.used is None or self.distance(H, self.used) > 3 * self.CHANGE_PX
            return self.used, "Camera vừa bị xê dịch, đang đo lại." if self.moved else "", False
        self.moved = False
        self.used, self.looks = np.mean(self.looks, axis=0), []
        return self.used, "", True

    @property
    def shift(self) -> float:
        return 0.0 if self.used is None else self.distance(self.used, np.eye(3))
