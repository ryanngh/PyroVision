"""Feat 03: BGR -> HSV -> Threshold -> Morphology (kèm tiền xử lý tối thiểu)."""
from dataclasses import dataclass

import cv2
import numpy as np

# Kích thước a x b: PHẢI trùng kích thước dùng khi hiệu chuẩn Homography (Feat 01)
FRAME_SIZE = (640, 360)


@dataclass
class SegParams:
    h_max: int = 25        # dải đỏ-cam: H thuộc [0, h_max] (cắt bớt vàng nhạt)
    h_red_min: int = 170   # dải đỏ cuối vòng màu: H thuộc [h_red_min, 179]
    s_min: int = 130       # độ bão hòa tối thiểu
    v_min: int = 210       # độ sáng tối thiểu (loại vật vàng/cam thường trong phòng)
    open_k: int = 3        # kernel mở: xóa đốm nhiễu
    close_k: int = 9       # kernel đóng: nối vùng đứt, lấp lỗ


def preprocess(frame):
    """Resize + Gaussian blur. Khi có K, dist (Feat 01) thì undistort TRƯỚC hàm này."""
    small = cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (5, 5), 0)


def _kernel(k):
    k = max(1, int(k) | 1)  # ép kích thước lẻ
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def segment_fire(bgr, p: SegParams):
    """Trả về Fire Mask nhị phân (0/255)."""
    h_max = int(np.clip(p.h_max, 0, 179))
    h_red_min = int(np.clip(p.h_red_min, 0, 179))
    s_min = int(np.clip(p.s_min, 0, 255))
    v_min = int(np.clip(p.v_min, 0, 255))

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(
        hsv,
        np.array((0, s_min, v_min), dtype=np.uint8),
        np.array((h_max, 255, 255), dtype=np.uint8),
    )
    high = cv2.inRange(
        hsv,
        np.array((h_red_min, s_min, v_min), dtype=np.uint8),
        np.array((179, 255, 255), dtype=np.uint8),
    )
    mask = cv2.bitwise_or(low, high)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(p.open_k))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(p.close_k))
