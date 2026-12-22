"""Feat 04: Contour -> lọc diện tích -> điểm đáy -> lọc ổn định theo thời gian.

Mỗi vùng màu lửa được theo dõi riêng, để một vật cam tĩnh có diện tích lớn
không che mất ngọn lửa nhỏ hơn.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetParams:
    min_area: int = 300        # A_min (pixel, trên ảnh 640x360)
    median_n: int = 7          # cửa sổ trung vị N thuộc [5, 9]
    confirm_k: int = 10        # số khung liên tiếp K để xác nhận
    flicker_min: float = 0.04  # độ biến đổi hình dạng tối thiểu để xác nhận (1 - IoU)
    flicker_off: float = 0.02  # ngưỡng trễ để tắt (tránh nhấp nháy trạng thái)
    flicker_n: int = 15
    max_jump: int = 80         # khoảng dịch tối đa giữa 2 khung (pixel)
    core_v: int = 240          # pixel đủ chói để tính là lõi sáng
    core_min: int = 35         # % pixel lõi sáng tối thiểu của vùng lửa
    max_missed: int = 3        # số khung được mất dấu sau khi đã xác nhận


@dataclass
class Detection:
    confirmed: bool
    bbox: tuple                # (x, y, w, h)
    raw_point: tuple           # (u, v) của khung hiện tại
    point: tuple               # (u, v) sau lọc trung vị -> đầu vào Feat 05
    area: float
    flicker: float
    count: int
    core: float                # % pixel lõi sáng (trung vị trượt)
    top_point: tuple = (0.0, 0.0)  # (u_t, v_t) -> dự phòng đo chiều cao (Feat 05.4)


class _Track:
    def __init__(self, p):
        self.points = deque(maxlen=p.median_n)
        self.changes = deque(maxlen=p.flicker_n)
        self.cores = deque(maxlen=p.median_n)
        self.shape = None
        self.center = None
        self.count = self.missed = 0
        self.confirmed = False

    def update(self, c, p):
        x, y, w, h = c["bbox"]
        self.center = (x + w / 2, y + h / 2)
        self.points.append((x + w / 2, y + h))  # u = x + w/2, v = y + h
        # Chuẩn hóa hình dạng về 64x64: tịnh tiến/phóng to không tính là "bập bùng"
        shape = cv2.resize(c["mask"], (64, 64), interpolation=cv2.INTER_NEAREST) > 0
        if self.shape is not None:
            union = np.logical_or(shape, self.shape).sum()
            inter = np.logical_and(shape, self.shape).sum()
            self.changes.append(1 - inter / union if union else 0.0)
        self.shape = shape
        self.count += 1
        self.missed = 0
        self.cores.append(c["core"])

        # Xét lại độ chói và dùng ngưỡng trễ cho độ bập bùng
        if self.core < p.core_min or (self.confirmed and self.flicker < p.flicker_off):
            self.confirmed = False
        elif self.count >= p.confirm_k and self.flicker >= p.flicker_min:
            self.confirmed = True
        self.current = c

    @property
    def core(self):
        return float(np.median(self.cores))

    @property
    def flicker(self):
        return float(np.mean(self.changes)) if self.changes else 0.0


class FireDetector:
    def __init__(self, params=None):
        self.p = params or DetParams()
        self.tracks = []

    def reset(self):
        self.tracks = []

    def _candidates(self, mask, bgr):
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.p.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            local = np.zeros((h, w), np.uint8)
            cv2.drawContours(local, [cnt], -1, 255, -1, offset=(-x, -y))
            value = bgr[y:y + h, x:x + w].max(axis=2)  # kênh V của HSV
            pixels = value[local > 0]
            core = float(100 * np.mean(pixels >= self.p.core_v)) if pixels.size else 0.0
            out.append({
                "bbox": (x, y, w, h),
                "area": area,
                "mask": local,
                "core": core,
            })
        return sorted(out, key=lambda c: -c["area"])

    def process(self, mask, bgr):
        """Trả về danh sách Detection của khung này; vùng đã xác nhận đứng đầu."""
        free = list(self.tracks)
        seen = []
        for c in self._candidates(mask, bgr):
            x, y, w, h = c["bbox"]
            center = (x + w / 2, y + h / 2)
            dist = lambda t: np.hypot(t.center[0] - center[0], t.center[1] - center[1])
            best = min(free, key=dist, default=None)
            if best is not None and dist(best) <= self.p.max_jump:
                free.remove(best)
            else:
                best = _Track(self.p)
            best.update(c, self.p)
            seen.append(best)

        # Chưa xác nhận thì mất 1 khung là đếm lại; đã xác nhận thì cho phép chớp tắt
        kept = []
        for t in free:
            t.missed += 1
            if t.confirmed and t.missed <= self.p.max_missed:
                kept.append(t)
        self.tracks = seen + kept

        results = []
        for t in seen:
            u, v = np.median(np.array(t.points), axis=0)
            x, y, w, h = t.current["bbox"]
            results.append(Detection(
                t.confirmed,
                t.current["bbox"],
                t.points[-1],
                (float(u), float(v)),
                t.current["area"],
                t.flicker,
                t.count,
                t.core,
                (x + w / 2, float(y)),
            ))
        results.sort(key=lambda d: (not d.confirmed, -d.area))
        return results
