"""Định vị chân đám cháy trên mặt phẳng sàn bằng Homography và tính khoảng cách."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from pyrovision.calibration.homography import pixel_to_world

_MIN_SCALE = 1e-9


def localize_fire(
    bottom_pt: Sequence[float],
    H: np.ndarray | Sequence[Sequence[float]],
    camera_xyz_cm: Sequence[float],
) -> dict[str, float]:
    """Đổi điểm đáy (u, v) px sang tọa độ sàn (X, Y) cm và tính khoảng cách Ds, D3D."""
    if isinstance(bottom_pt, (str, bytes)):
        raise ValueError("bottom_pt phải gồm đúng 2 tọa độ số thực (u, v).")
    try:
        u, v = (float(val) for val in bottom_pt)
    except (TypeError, ValueError) as exc:
        raise ValueError("bottom_pt phải gồm đúng 2 tọa độ số thực (u, v).") from exc
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError("bottom_pt phải gồm các số hữu hạn.")

    if H is None:
        raise ValueError("Ma trận Homography H không được rỗng.")
    try:
        H_arr = np.asarray(H, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Ma trận Homography H không hợp lệ.") from exc
    if H_arr.shape != (3, 3) or not np.all(np.isfinite(H_arr)):
        raise ValueError("Ma trận Homography H phải có kích thước 3x3 hợp lệ.")

    if isinstance(camera_xyz_cm, (str, bytes)):
        raise ValueError("camera_xyz_cm phải gồm đúng 3 tọa độ (Xc, Yc, hc).")
    try:
        xc, yc, hc = (float(val) for val in camera_xyz_cm)
    except (TypeError, ValueError) as exc:
        raise ValueError("camera_xyz_cm phải gồm đúng 3 tọa độ (Xc, Yc, hc).") from exc
    if not (math.isfinite(xc) and math.isfinite(yc) and math.isfinite(hc)):
        raise ValueError("camera_xyz_cm phải gồm các số hữu hạn.")
    if hc < 0.0:
        raise ValueError("Độ cao camera hc phải không âm.")

    scale = float(H_arr[2, 0] * u + H_arr[2, 1] * v + H_arr[2, 2])
    if not math.isfinite(scale) or abs(scale) < _MIN_SCALE:
        raise ValueError("Điểm ảnh không chiếu được xuống mặt phẳng sàn (s = 0).")

    x_cm, y_cm = pixel_to_world(u, v, H_arr)
    if not (math.isfinite(x_cm) and math.isfinite(y_cm)):
        raise ValueError("Tọa độ sàn sau khi chiếu không hữu hạn.")

    d_floor_cm = math.hypot(x_cm - xc, y_cm - yc)
    d_3d_cm = math.hypot(d_floor_cm, hc)

    return {
        "x_cm": float(x_cm),
        "y_cm": float(y_cm),
        "d_floor_cm": float(d_floor_cm),
        "d_3d_cm": float(d_3d_cm),
    }


def estimate_distance_pinhole(focal_px: float, ref_size_cm: float, ref_size_px: float) -> float:
    """Ước lượng khoảng cách dự phòng theo mô hình camera lỗ kim: D = f * S_ref / s_px."""
    try:
        f, s_real, s_px = float(focal_px), float(ref_size_cm), float(ref_size_px)
    except (TypeError, ValueError) as exc:
        raise ValueError("Các tham số phải là số thực.") from exc
    if not all(math.isfinite(val) for val in (f, s_real, s_px)):
        raise ValueError("Các tham số phải là số hữu hạn.")
    if f <= 0.0 or s_real <= 0.0 or s_px <= 0.0:
        raise ValueError("Tiêu cự, kích thước thật và kích thước ảnh phải lớn hơn 0.")
    return float((f * s_real) / s_px)
