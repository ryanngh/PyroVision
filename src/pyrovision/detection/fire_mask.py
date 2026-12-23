"""Feat 03: Phân vùng lửa theo không gian màu HSV và xử lý hình thái học (Opening -> Closing)."""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_HSV = {"h_min": 170, "h_max": 25, "s_min": 130, "v_min": 210}
DEFAULT_MORPH_KSIZE = 5


def _ellipse_kernel(k: int) -> np.ndarray:
    k = max(1, int(k) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def segment_fire(frame_bgr: np.ndarray, cfg: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Tách mặt nạ vùng lửa từ ảnh BGR đã tiền xử lý; trả về (fire_mask, hsv_mask)."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Khung hình đầu vào phải là ảnh BGR 3 kênh khác rỗng.")

    cfg = cfg or {}
    hsv_cfg = {**DEFAULT_HSV, **(cfg.get("hsv") or {})}
    h_min = int(hsv_cfg["h_min"])
    h_max = int(hsv_cfg["h_max"])
    s_min = int(hsv_cfg["s_min"])
    v_min = int(hsv_cfg["v_min"])
    morph_k = int(cfg.get("morph_ksize", DEFAULT_MORPH_KSIZE))

    if not (0 <= h_min <= 179 and 0 <= h_max <= 179):
        raise ValueError("h_min và h_max phải nằm trong khoảng [0, 179].")
    if not (0 <= s_min <= 255 and 0 <= v_min <= 255):
        raise ValueError("s_min và v_min phải nằm trong khoảng [0, 255].")
    if morph_k < 0:
        raise ValueError("morph_ksize phải không âm.")

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    if h_min <= h_max:
        hsv_mask = cv2.inRange(
            hsv,
            np.array((h_min, s_min, v_min), dtype=np.uint8),
            np.array((h_max, 255, 255), dtype=np.uint8),
        )
    else:
        low = cv2.inRange(
            hsv,
            np.array((0, s_min, v_min), dtype=np.uint8),
            np.array((h_max, 255, 255), dtype=np.uint8),
        )
        high = cv2.inRange(
            hsv,
            np.array((h_min, s_min, v_min), dtype=np.uint8),
            np.array((179, 255, 255), dtype=np.uint8),
        )
        hsv_mask = cv2.bitwise_or(low, high)

    if morph_k <= 1:
        return hsv_mask, hsv_mask

    kernel = _ellipse_kernel(morph_k)
    fire_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, kernel)
    fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_CLOSE, kernel)
    return fire_mask, hsv_mask
