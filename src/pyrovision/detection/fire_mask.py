"""Feat 03: Phân vùng lửa theo không gian màu HSV và xử lý hình thái học (Opening -> Closing)."""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_HSV = {"h_min": 170, "h_max": 25, "s_min": 130, "v_min": 210}
DEFAULT_MORPH_KSIZE = 5
DEFAULT_OPEN_KSIZE = 3
DEFAULT_CLOSE_KSIZE = 11
DEFAULT_CORE_V_MIN = 240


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
    has_split = ("open_ksize" in cfg) or ("close_ksize" in cfg)
    open_k = int(cfg.get("open_ksize", DEFAULT_OPEN_KSIZE))
    close_k = int(cfg.get("close_ksize", morph_k if "morph_ksize" in cfg else DEFAULT_CLOSE_KSIZE))
    core_v_min = int(cfg.get("core_v_min", DEFAULT_CORE_V_MIN))

    if not (0 <= h_min <= 179 and 0 <= h_max <= 179):
        raise ValueError("h_min và h_max phải nằm trong khoảng [0, 179].")
    if not (0 <= s_min <= 255 and 0 <= v_min <= 255):
        raise ValueError("s_min và v_min phải nằm trong khoảng [0, 255].")
    if morph_k < 0 or open_k < 0 or close_k < 0:
        raise ValueError("morph_ksize, open_ksize và close_ksize phải không âm.")
    if not (0 <= core_v_min <= 255):
        raise ValueError("core_v_min phải nằm trong khoảng [0, 255].")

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

    if not has_split and morph_k <= 1:
        return hsv_mask, hsv_mask

    # Opening nhẹ (mặc định 3x3) chỉ xóa đốm nhiễu 1-2 px, không gọt mất lưỡi lửa mảnh
    fire_mask = (
        cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, _ellipse_kernel(open_k))
        if open_k > 1
        else hsv_mask.copy()
    )

    # Bù lõi lửa trắng nóng (V >= core_v_min) trong vùng lân cận mask đã lọc nhiễu
    core_mask = None
    if core_v_min > 0 and close_k > 1:
        core_mask = (hsv[:, :, 2] >= core_v_min).astype(np.uint8) * 255
        halo = cv2.dilate(fire_mask, _ellipse_kernel(max(close_k, 7)))
        fire_mask = cv2.bitwise_or(fire_mask, cv2.bitwise_and(core_mask, halo))

    # Closing mạnh hơn (mặc định 9-11x11) để hàn kín viền và nối liền thân lửa
    if close_k > 1:
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_CLOSE, _ellipse_kernel(close_k))
        # Lấp nốt ruột lửa trắng nóng rộng nằm kín trong vòng lửa (không nuốt nền tối / tường trắng ngoài)
        if core_mask is not None:
            contours, _ = cv2.findContours(fire_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(fire_mask)
            cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
            fire_mask = cv2.bitwise_or(fire_mask, cv2.bitwise_and(core_mask, filled))
    return fire_mask, hsv_mask
