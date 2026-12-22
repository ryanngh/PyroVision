"""Tính góc Pan–Tilt từ vị trí cụm Pan–Tilt tới mục tiêu và kẹp giới hạn an toàn."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_PANTILT_LIMITS: dict[str, Any] = {
    "pan": [0.0, 180.0],
    "tilt": [0.0, 180.0],
    "pan_offset": 90.0,
    "tilt_offset": 90.0,
}


def clamp_angle(angle_deg: float, min_deg: float, max_deg: float) -> tuple[float, bool]:
    """Kẹp góc vào khoảng [min_deg, max_deg] và trả về (góc_sau_kẹp, bị_kẹp)."""
    try:
        ang, lo, hi = float(angle_deg), float(min_deg), float(max_deg)
    except (TypeError, ValueError) as exc:
        raise ValueError("Góc và giới hạn kẹp phải là số thực.") from exc
    if not all(math.isfinite(val) for val in (ang, lo, hi)):
        raise ValueError("Góc và giới hạn kẹp phải là số hữu hạn.")
    if lo > hi:
        raise ValueError(f"Giới hạn góc không hợp lệ: {lo} > {hi}.")
    out = min(hi, max(lo, ang))
    return float(out), out != ang


def compute_pantilt_angles(
    target_xy_cm: Sequence[float],
    pantilt_xyz_cm: Sequence[float],
    limits_deg: Mapping[str, Any] | None = None,
    z_target_cm: float = 0.0,
) -> dict[str, float | bool]:
    """Tính góc Servo Pan–Tilt với trục +Y hướng thẳng vào sàn và kẹp miền an toàn."""
    if isinstance(target_xy_cm, (str, bytes)):
        raise ValueError("target_xy_cm phải gồm đúng 2 tọa độ (X, Y).")
    try:
        tx, ty = (float(val) for val in target_xy_cm)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_xy_cm phải gồm đúng 2 tọa độ (X, Y).") from exc
    if not (math.isfinite(tx) and math.isfinite(ty)):
        raise ValueError("target_xy_cm phải gồm các số hữu hạn.")

    if isinstance(pantilt_xyz_cm, (str, bytes)):
        raise ValueError("pantilt_xyz_cm phải gồm đúng 3 tọa độ (Xp, Yp, hp).")
    try:
        px, py, hp = (float(val) for val in pantilt_xyz_cm)
    except (TypeError, ValueError) as exc:
        raise ValueError("pantilt_xyz_cm phải gồm đúng 3 tọa độ (Xp, Yp, hp).") from exc
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(hp)):
        raise ValueError("pantilt_xyz_cm phải gồm các số hữu hạn.")
    if hp < 0.0:
        raise ValueError("Độ cao cụm Pan–Tilt hp phải không âm.")

    try:
        zt = float(z_target_cm)
    except (TypeError, ValueError) as exc:
        raise ValueError("z_target_cm phải là số thực.") from exc
    if not math.isfinite(zt):
        raise ValueError("z_target_cm phải là số hữu hạn.")

    lim = dict(DEFAULT_PANTILT_LIMITS)
    if limits_deg is not None:
        if not isinstance(limits_deg, Mapping):
            raise ValueError("limits_deg phải là dict hoặc None.")
        lim.update(limits_deg)

    try:
        pan_min, pan_max = (float(val) for val in lim["pan"])
        tilt_min, tilt_max = (float(val) for val in lim["tilt"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Giới hạn pan/tilt phải là cặp [min, max].") from exc

    try:
        pan_offset = float(lim["pan_offset"])
        tilt_offset = float(lim["tilt_offset"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("pan_offset và tilt_offset phải là số thực.") from exc
    if not (math.isfinite(pan_offset) and math.isfinite(tilt_offset)):
        raise ValueError("pan_offset và tilt_offset phải là số hữu hạn.")

    dx = tx - px
    dy = ty - py
    dz = zt - hp
    d_xy_cm = math.hypot(dx, dy)

    pan_rel_deg = math.degrees(math.atan2(dx, dy))
    tilt_rel_deg = math.degrees(math.atan2(dz, d_xy_cm))

    pan_sign = -1.0 if bool(lim.get("pan_invert", False)) else 1.0
    tilt_sign = -1.0 if bool(lim.get("tilt_invert", False)) else 1.0

    pan_deg, pan_clamped = clamp_angle(pan_offset + pan_sign * pan_rel_deg, pan_min, pan_max)
    tilt_deg, tilt_clamped = clamp_angle(tilt_offset + tilt_sign * tilt_rel_deg, tilt_min, tilt_max)

    return {
        "pan_deg": pan_deg,
        "tilt_deg": tilt_deg,
        "pan_rel_deg": float(pan_rel_deg),
        "tilt_rel_deg": float(tilt_rel_deg),
        "d_xy_cm": float(d_xy_cm),
        "clamped": bool(pan_clamped or tilt_clamped),
    }
