"""Feat 04: Phát hiện đường bao, trích điểm đáy và lọc ổn định theo thời gian."""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

DEFAULT_MIN_AREA = 300
DEFAULT_MEDIAN_WINDOW = 7
DEFAULT_CONFIRM_FRAMES = 3


def find_fire_target(fire_mask: np.ndarray, min_area: int = DEFAULT_MIN_AREA) -> dict | None:
    """Tìm vùng lửa lớn nhất đạt ngưỡng diện tích và trả về khung bao + điểm đáy (u, v)."""
    if fire_mask is None or fire_mask.size == 0 or fire_mask.ndim != 2:
        raise ValueError("fire_mask phải là ảnh nhị phân 2D khác rỗng.")
    if min_area < 0:
        raise ValueError("min_area phải không âm.")

    contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            valid.append((area, cnt))
    if not valid:
        return None

    area, best = max(valid, key=lambda item: item[0])
    x, y, w, h = cv2.boundingRect(best)
    return {
        "bbox": (x, y, w, h),
        "bottom_pt": (x + w / 2.0, float(y + h)),
        "top_pt": (x + w / 2.0, float(y)),
        "area": float(area),
        "count": len(valid),
        "contour": best,
    }


class FireTracker:
    """Bộ lọc trung vị trượt cho điểm đáy và bộ đếm xác nhận cháy đa khung hình."""

    def __init__(self, window: int = DEFAULT_MEDIAN_WINDOW, confirm_frames: int = DEFAULT_CONFIRM_FRAMES):
        self.window = max(1, int(window))
        self.confirm_frames = max(1, int(confirm_frames))
        self.streak = 0
        self.history: deque[tuple[float, float]] = deque(maxlen=self.window)

    def configure(self, window: int, confirm_frames: int) -> None:
        self.window = max(1, int(window))
        self.confirm_frames = max(1, int(confirm_frames))
        self.history = deque(self.history, maxlen=self.window)

    def reset(self) -> None:
        self.streak = 0
        self.history.clear()

    def update(self, raw_pt: tuple[float, float] | None) -> tuple[bool, tuple[float, float] | None]:
        if raw_pt is None:
            self.reset()
            return False, None

        self.history.append((float(raw_pt[0]), float(raw_pt[1])))
        self.streak += 1
        pts = np.array(self.history, dtype=np.float64)
        u, v = np.median(pts, axis=0)
        return self.streak >= self.confirm_frames, (float(u), float(v))
