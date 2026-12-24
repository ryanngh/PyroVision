"""Đọc/ghi file cấu hình JSON (tọa độ vật lý và kết quả hiệu chuẩn)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT_DIR / "configs" / "config.json"

# Hằng số hình học cố định của cụm giá đỡ (đơn vị: cm)
DEFAULT_PANTILT_XY_CM: tuple[float, float] = (25.0, -24.0)
PANTILT_Z_CM: float = 10.0
CAMERA_Z_CM: float = 18.0
CAMERA_Y_OFFSET_CM: float = -5.0


def _to_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} phải là số thực.")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} phải là số thực.") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} phải là số hữu hạn.")
    return out


def _parse_coords(raw: Any, name: str, expected_len: int) -> list[float]:
    if isinstance(raw, (str, bytes, Mapping)):
        raise ValueError(f"{name} phải gồm đúng {expected_len} tọa độ số thực.")
    try:
        vals = list(raw)
    except TypeError as exc:
        raise ValueError(f"{name} phải gồm đúng {expected_len} tọa độ số thực.") from exc
    if len(vals) != expected_len:
        raise ValueError(f"{name} phải gồm đúng {expected_len} tọa độ số thực.")
    return [_to_finite_float(v, f"{name}[{i}]") for i, v in enumerate(vals)]


def get_pantilt_xy_cm(cfg: Mapping[str, Any]) -> tuple[float, float]:
    """Lấy tọa độ mặt bằng (X, Y) của cụm Pan–Tilt từ cấu hình."""
    if cfg.get("pantilt_xy_cm") is not None:
        x, y = _parse_coords(cfg["pantilt_xy_cm"], "pantilt_xy_cm", 2)
        return (x, y)
    if cfg.get("pantilt_xyz_cm") is not None:
        x, y, _ = _parse_coords(cfg["pantilt_xyz_cm"], "pantilt_xyz_cm", 3)
        return (x, y)
    if cfg.get("device_xy_cm") is not None:
        x, y = _parse_coords(cfg["device_xy_cm"], "device_xy_cm", 2)
        return (x, y)
    if cfg.get("camera_xyz_cm") is not None:
        x, y, _ = _parse_coords(cfg["camera_xyz_cm"], "camera_xyz_cm", 3)
        return (x, y)
    return DEFAULT_PANTILT_XY_CM


def get_pantilt_z_cm(_cfg: Mapping[str, Any] | None = None) -> float:
    """Trả về hằng số cứng độ cao Z của cụm Pan–Tilt (cm)."""
    return PANTILT_Z_CM


def get_camera_z_cm(_cfg: Mapping[str, Any] | None = None) -> float:
    """Trả về hằng số cứng độ cao Z của camera (cm)."""
    return CAMERA_Z_CM


def derive_pantilt_xyz_cm(pantilt_xy_cm: Sequence[float]) -> tuple[float, float, float]:
    """Ghép (X, Y) của Pan–Tilt với hằng số cứng Z_pantilt."""
    px, py = _parse_coords(pantilt_xy_cm, "pantilt_xy_cm", 2)
    return (px, py, PANTILT_Z_CM)


def derive_camera_xyz_cm(pantilt_xy_cm: Sequence[float]) -> tuple[float, float, float]:
    """Suy ra tọa độ 3D camera từ Pan–Tilt: X_cam = X_pt, Y_cam = Y_pt - 5, Z_cam = 18 cm."""
    px, py = _parse_coords(pantilt_xy_cm, "pantilt_xy_cm", 2)
    return (px, py + CAMERA_Y_OFFSET_CM, CAMERA_Z_CM)


def get_pantilt_xyz_cm(cfg: Mapping[str, Any]) -> tuple[float, float, float]:
    """Lấy tọa độ 3D (X_pt, Y_pt, 10.0) của cụm Pan–Tilt."""
    return derive_pantilt_xyz_cm(get_pantilt_xy_cm(cfg))


def get_camera_xyz_cm(cfg: Mapping[str, Any]) -> tuple[float, float, float]:
    """Lấy tọa độ 3D camera (X_pt, Y_pt - 5.0, 18.0) suy ra từ Pan–Tilt."""
    return derive_camera_xyz_cm(get_pantilt_xy_cm(cfg))


def set_pantilt_xy_cm(cfg: dict[str, Any], pantilt_xy_cm: Sequence[float]) -> None:
    """Chỉ lưu (X, Y) của Pan–Tilt; tọa độ camera và 2 độ cao Z đều suy ra / cố định."""
    px, py = _parse_coords(pantilt_xy_cm, "pantilt_xy_cm", 2)
    cfg["pantilt_xy_cm"] = [px, py]
    cfg.pop("pantilt_xyz_cm", None)
    cfg.pop("camera_xyz_cm", None)
    cfg.pop("camera_z_cm", None)
    cfg.pop("pantilt_z_cm", None)
    cfg.pop("device_xy_cm", None)


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_config(cfg: dict, path: Path = DEFAULT_CONFIG) -> None:
    Path(path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
