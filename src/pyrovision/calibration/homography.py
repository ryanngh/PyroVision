"""Hiệu chuẩn mặt phẳng sàn bằng phép biến đổi Homography (pixel <-> tọa độ sàn cm)."""

from pathlib import Path

import cv2
import numpy as np

from pyrovision.camera import open_camera, resize_frame
from pyrovision.config import DEFAULT_CONFIG


def build_rect_world_pts(
    width_cm: float, depth_cm: float, x0: float = 0.0, y0: float = 0.0
) -> list[list[float]]:
    """Tạo 4 điểm mốc hình chữ nhật P1..P4 (ngược chiều kim đồng hồ từ gốc dưới-trái)."""
    if width_cm <= 0 or depth_cm <= 0:
        raise ValueError("Chiều rộng và chiều sâu vùng sàn phải lớn hơn 0 cm.")
    return [
        [float(x0), float(y0)],
        [float(x0 + width_cm), float(y0)],
        [float(x0 + width_cm), float(y0 + depth_cm)],
        [float(x0), float(y0 + depth_cm)],
    ]


def compute_homography(img_pts: list, world_pts: list) -> tuple[np.ndarray, float]:
    """Tính ma trận Homography H (pixel -> sàn cm) và sai số chiếu trung bình (cm)."""
    if len(img_pts) < 4 or len(img_pts) != len(world_pts):
        raise ValueError("Cần tối thiểu 4 cặp điểm và số lượng img_pts phải bằng world_pts.")

    src = np.array(img_pts, dtype=np.float64)
    dst = np.array(world_pts, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        raise ValueError("Không tính được Homography (các điểm mốc có thể thẳng hàng).")

    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    mean_err_cm = float(np.mean(np.linalg.norm(proj - dst, axis=1)))
    return H, mean_err_cm


def pixel_to_world(u: float, v: float, H: np.ndarray) -> tuple[float, float]:
    """Chiếu 1 điểm ảnh (u, v) px sang tọa độ sàn (X, Y) cm qua ma trận H."""
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, H)[0, 0]
    return float(out[0]), float(out[1])


def project_world_to_pixel(pts_cm: list[list[float]], H_inv: np.ndarray) -> np.ndarray:
    """Chiếu danh sách tọa độ sàn (cm) về tọa độ ảnh (px) qua H^-1."""
    arr = np.array(pts_cm, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(arr, H_inv).reshape(-1, 2)


def build_bev_transform(
    world_pts_cm: list[list[float]],
    H: np.ndarray,
    size_px: int = 288,
    pad_px: int | tuple[int, int, int, int] = 28,
    height_px: int | None = None,
) -> dict:
    """Tạo ma trận warpPerspective và hàm đổi tọa độ cho góc nhìn từ trên xuống (Y hướng lên)."""
    w_px = size_px
    h_px = size_px if height_px is None else height_px
    wpts = np.array(world_pts_cm, dtype=np.float64)
    x0, y0 = float(wpts[:, 0].min()), float(wpts[:, 1].min())
    x1, y1 = float(wpts[:, 0].max()), float(wpts[:, 1].max())
    span_x, span_y = max(x1 - x0, 1.0), max(y1 - y0, 1.0)

    if isinstance(pad_px, tuple):
        pad_l, pad_t, pad_r, pad_b = pad_px
    else:
        pad_l = pad_t = pad_r = pad_b = int(pad_px)
    inner_w = max(w_px - pad_l - pad_r, 16)
    inner_h = max(h_px - pad_t - pad_b, 16)
    scale = min(inner_w / span_x, inner_h / span_y)
    ox = pad_l + (inner_w - span_x * scale) / 2.0
    oy = pad_t + (inner_h - span_y * scale) / 2.0

    T_bev = np.array(
        [[scale, 0.0, ox - scale * x0], [0.0, -scale, oy + scale * y1], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    M_bev = T_bev @ H

    def world_to_bev(wx: float, wy: float) -> tuple[float, float]:
        return ox + (wx - x0) * scale, oy + (y1 - wy) * scale

    def bev_to_world(bx: float, by: float) -> tuple[float, float]:
        return x0 + (bx - ox) / scale, y1 - (by - oy) / scale

    return {
        "M_bev": M_bev,
        "bounds": (x0, y0, x1, y1),
        "size": (w_px, h_px),
        "scale": scale,
        "world_to_bev": world_to_bev,
        "bev_to_world": bev_to_world,
    }


def open_source(source: str, cfg: dict):
    """Mở camera trực tiếp hoặc đọc ảnh tĩnh rồi chuẩn hóa kích thước."""
    is_cam = source.isdigit() or source.lower() == "sony" or source.lower().startswith("dshow:")
    if is_cam:
        return open_camera(source), None
    raw = cv2.imread(source)
    if raw is None:
        raise FileNotFoundError(f"Không mở được tệp ảnh: {source}")
    return None, resize_frame(raw, cfg)


def calibrate_floor_interactive(source: str | None = None, cfg_path: Path = DEFAULT_CONFIG) -> None:
    """Mở giao diện hiệu chuẩn mặt phẳng sàn (chế độ chọn điểm mốc)."""
    from .ui import run_calibration_ui

    run_calibration_ui(source, cfg_path, initial_mode="calibrate")


def verify_homography_interactive(source: str | None = None, cfg_path: Path = DEFAULT_CONFIG) -> None:
    """Mở giao diện hiệu chuẩn mặt phẳng sàn (chế độ kiểm tra trực quan)."""
    from .ui import run_calibration_ui

    run_calibration_ui(source, cfg_path, initial_mode="verify")
