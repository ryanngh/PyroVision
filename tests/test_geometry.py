"""Kiểm tra mô-đun định vị Homography và tính góc Pan–Tilt."""

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyrovision.calibration import build_rect_world_pts, compute_homography
from pyrovision.config import (
    CAMERA_Y_OFFSET_CM,
    CAMERA_Z_CM,
    PANTILT_Z_CM,
    derive_camera_xyz_cm,
    derive_pantilt_xyz_cm,
    get_camera_xyz_cm,
    get_camera_z_cm,
    get_pantilt_xy_cm,
    get_pantilt_xyz_cm,
    get_pantilt_z_cm,
    load_config,
    set_pantilt_xy_cm,
)
from pyrovision.control import (
    DEFAULT_PANTILT_LIMITS,
    clamp_angle,
    compute_pantilt_angles,
    estimate_distance_pinhole,
    localize_fire,
)


def _assert_raises(exc_type: type[Exception], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Phải báo lỗi {exc_type.__name__} cho {fn.__name__}.")


def test_localize() -> None:
    world = build_rect_world_pts(50.0, 50.0)
    H_true = np.array([[0.25, 0.0, -30.0], [0.0, -0.35, 210.0], [0.0, -0.0005, 1.0]])
    H_inv = np.linalg.inv(H_true)
    img_pts = cv2.perspectiveTransform(
        np.array(world, dtype=np.float64).reshape(-1, 1, 2), H_inv
    ).reshape(-1, 2).tolist()
    H_est, _ = compute_homography(img_pts, world)

    mid_px = cv2.perspectiveTransform(np.array([[[25.0, 25.0]]], dtype=np.float64), H_inv)[0, 0]
    loc = localize_fire((mid_px[0], mid_px[1]), H_est, (25.0, 0.0, 60.0))
    assert set(loc.keys()) == {"x_cm", "y_cm", "d_floor_cm", "d_3d_cm"}
    assert math.isclose(loc["x_cm"], 25.0, abs_tol=1e-3)
    assert math.isclose(loc["y_cm"], 25.0, abs_tol=1e-3)
    assert math.isclose(loc["d_floor_cm"], 25.0, abs_tol=1e-3)
    assert math.isclose(loc["d_3d_cm"], 65.0, abs_tol=1e-3)

    corner_px = cv2.perspectiveTransform(np.array([[[50.0, 40.0]]], dtype=np.float64), H_inv)[0, 0]
    loc2 = localize_fire(corner_px, H_est.tolist(), [10.0, 10.0, 40.0])
    assert math.isclose(loc2["d_floor_cm"], 50.0, abs_tol=1e-3)
    assert math.isclose(loc2["d_3d_cm"], math.hypot(50.0, 40.0), abs_tol=1e-3)

    assert math.isclose(estimate_distance_pinhole(800.0, 20.0, 160.0), 100.0, rel_tol=1e-9)
    _assert_raises(ValueError, estimate_distance_pinhole, 0.0, 20.0, 160.0)
    _assert_raises(ValueError, estimate_distance_pinhole, 800.0, -5.0, 160.0)
    _assert_raises(ValueError, estimate_distance_pinhole, None, 20.0, 160.0)

    H_vanish = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, -10.0]])
    _assert_raises(ValueError, localize_fire, (10.0, 0.0), H_vanish, (0.0, 0.0, 50.0))
    _assert_raises(ValueError, localize_fire, (10.0, 20.0), None, (0.0, 0.0, 50.0))
    _assert_raises(ValueError, localize_fire, (10.0, 20.0), "bad", (0.0, 0.0, 50.0))
    _assert_raises(ValueError, localize_fire, "12", H_est, (0.0, 0.0, 50.0))
    _assert_raises(ValueError, localize_fire, (10.0, 20.0), H_est, "123")
    _assert_raises(ValueError, localize_fire, (10.0, 20.0), np.eye(2), (0.0, 0.0, 50.0))
    _assert_raises(ValueError, localize_fire, (float("nan"), 20.0), H_est, (0.0, 0.0, 50.0))
    _assert_raises(ValueError, localize_fire, (10.0, 20.0), H_est, (0.0, 0.0, -1.0))


def test_pantilt() -> None:
    pt_xyz = (25.0, 20.0, 40.0)

    front = compute_pantilt_angles((25.0, 60.0), pt_xyz)
    assert set(front.keys()) == {"pan_deg", "tilt_deg", "pan_rel_deg", "tilt_rel_deg", "d_xy_cm", "clamped"}
    assert math.isclose(front["d_xy_cm"], 40.0, abs_tol=1e-6)
    assert math.isclose(front["pan_rel_deg"], 0.0, abs_tol=1e-6)
    assert math.isclose(front["tilt_rel_deg"], -45.0, abs_tol=1e-6)
    assert math.isclose(front["pan_deg"], 90.0, abs_tol=1e-6)
    assert math.isclose(front["tilt_deg"], 45.0, abs_tol=1e-6)
    assert front["clamped"] is False

    right = compute_pantilt_angles((45.0, 40.0), pt_xyz)
    assert math.isclose(right["pan_rel_deg"], 45.0, abs_tol=1e-6)
    assert math.isclose(right["pan_deg"], 135.0, abs_tol=1e-6)
    assert right["clamped"] is False

    left = compute_pantilt_angles((5.0, 40.0), pt_xyz)
    assert math.isclose(left["pan_rel_deg"], -45.0, abs_tol=1e-6)
    assert math.isclose(left["pan_deg"], 45.0, abs_tol=1e-6)
    assert left["clamped"] is False

    due_right = compute_pantilt_angles((50.0, 20.0), pt_xyz)
    assert math.isclose(due_right["pan_rel_deg"], 90.0, abs_tol=1e-6)
    assert math.isclose(due_right["pan_deg"], 180.0, abs_tol=1e-6)
    assert due_right["clamped"] is False

    due_left = compute_pantilt_angles((0.0, 20.0), pt_xyz)
    assert math.isclose(due_left["pan_rel_deg"], -90.0, abs_tol=1e-6)
    assert math.isclose(due_left["pan_deg"], 0.0, abs_tol=1e-6)
    assert due_left["clamped"] is False

    under = compute_pantilt_angles((25.0, 20.0), pt_xyz)
    assert math.isclose(under["d_xy_cm"], 0.0, abs_tol=1e-9)
    assert math.isclose(under["pan_rel_deg"], 0.0, abs_tol=1e-9)
    assert math.isclose(under["tilt_rel_deg"], -90.0, abs_tol=1e-6)
    assert math.isclose(under["tilt_deg"], 0.0, abs_tol=1e-6)
    assert under["clamped"] is False

    level = compute_pantilt_angles((25.0, 60.0), pt_xyz, z_target_cm=40.0)
    assert math.isclose(level["tilt_rel_deg"], 0.0, abs_tol=1e-6)
    assert math.isclose(level["tilt_deg"], 90.0, abs_tol=1e-6)

    up = compute_pantilt_angles((25.0, 60.0), pt_xyz, z_target_cm=80.0)
    assert math.isclose(up["tilt_rel_deg"], 45.0, abs_tol=1e-6)
    assert math.isclose(up["tilt_deg"], 135.0, abs_tol=1e-6)

    inv_lim = {**DEFAULT_PANTILT_LIMITS, "pan_invert": True, "tilt_invert": True}
    inv_res = compute_pantilt_angles((45.0, 40.0), pt_xyz, limits_deg=inv_lim)
    assert math.isclose(inv_res["pan_deg"], 45.0, abs_tol=1e-6)
    assert inv_res["tilt_deg"] > 90.0

    behind_right = compute_pantilt_angles((50.0, 0.0), pt_xyz)
    assert behind_right["pan_rel_deg"] > 90.0
    assert math.isclose(behind_right["pan_deg"], 180.0, abs_tol=1e-6)
    assert behind_right["clamped"] is True

    behind_left = compute_pantilt_angles((0.0, 0.0), pt_xyz)
    assert behind_left["pan_rel_deg"] < -90.0
    assert math.isclose(behind_left["pan_deg"], 0.0, abs_tol=1e-6)
    assert behind_left["clamped"] is True

    tight_lim = {"pan": [30.0, 150.0], "tilt": [20.0, 140.0], "pan_offset": 90.0, "tilt_offset": 90.0}
    clamped_res = compute_pantilt_angles((25.0, 25.0), pt_xyz, limits_deg=tight_lim)
    assert math.isclose(clamped_res["tilt_deg"], 20.0, abs_tol=1e-6)
    assert clamped_res["clamped"] is True

    val, was_clamped = clamp_angle(195.0, 0.0, 180.0)
    assert val == 180.0 and was_clamped is True
    _assert_raises(ValueError, clamp_angle, 90.0, 120.0, 60.0)
    _assert_raises(ValueError, clamp_angle, None, 0.0, 180.0)
    _assert_raises(ValueError, compute_pantilt_angles, "12", pt_xyz)
    _assert_raises(ValueError, compute_pantilt_angles, (10.0, 20.0), "123")
    _assert_raises(ValueError, compute_pantilt_angles, (10.0, 20.0), (0.0, 0.0, -5.0))
    _assert_raises(
        ValueError,
        compute_pantilt_angles,
        (10.0, 20.0),
        pt_xyz,
        limits_deg={"pan": [150.0, 30.0], "tilt": [0.0, 180.0], "pan_offset": 90.0, "tilt_offset": 90.0},
    )
    _assert_raises(
        ValueError,
        compute_pantilt_angles,
        (10.0, 20.0),
        pt_xyz,
        limits_deg={"pan_offset": None},
    )


def test_derived_camera_config() -> None:
    cfg = load_config()
    assert "pantilt_xy_cm" in cfg
    assert "pantilt_xyz_cm" not in cfg
    assert "camera_xyz_cm" not in cfg
    assert "camera_z_cm" not in cfg
    assert "device_xy_cm" not in cfg
    assert "pantilt_z_cm" not in cfg

    pt_xy = get_pantilt_xy_cm(cfg)
    pt_xyz = get_pantilt_xyz_cm(cfg)
    cam_xyz = get_camera_xyz_cm(cfg)
    assert pt_xyz == derive_pantilt_xyz_cm(pt_xy) == (pt_xy[0], pt_xy[1], PANTILT_Z_CM)
    assert cam_xyz == derive_camera_xyz_cm(pt_xy) == (pt_xy[0], pt_xy[1] - 5.0, CAMERA_Z_CM)
    assert CAMERA_Y_OFFSET_CM == -5.0
    assert get_pantilt_z_cm(cfg) == PANTILT_Z_CM == 10.0
    assert get_camera_z_cm(cfg) == CAMERA_Z_CM == 18.0
    assert cam_xyz[0] == pt_xyz[0]
    assert math.isclose(cam_xyz[1], pt_xyz[1] - 5.0, abs_tol=1e-9)

    # Tương thích ngược với config cũ: lấy X, Y từ Pan-Tilt, suy ra Camera (X, Y-5, 18), Z cố định
    legacy = {"camera_xyz_cm": [12.0, -48.0, 99.0], "pantilt_xyz_cm": [25.0, -24.0, 50.0]}
    assert get_pantilt_xyz_cm(legacy) == (25.0, -24.0, 10.0)
    assert get_camera_xyz_cm(legacy) == (25.0, -29.0, 18.0)

    # set_pantilt_xy_cm chỉ lưu (X, Y) của Pan-Tilt và dọn key thừa
    set_pantilt_xy_cm(legacy, (15.0, -20.0))
    assert legacy == {"pantilt_xy_cm": [15.0, -20.0]}
    assert get_pantilt_xyz_cm(legacy) == (15.0, -20.0, 10.0)
    assert get_camera_xyz_cm(legacy) == (15.0, -25.0, 18.0)

    _assert_raises(ValueError, set_pantilt_xy_cm, {}, (10.0,))
    _assert_raises(ValueError, set_pantilt_xy_cm, {}, (10.0, -5.0, 10.0))
    _assert_raises(ValueError, set_pantilt_xy_cm, {}, (float("nan"), 0.0))
    _assert_raises(ValueError, set_pantilt_xy_cm, {}, (True, 0.0))


def test_config_and_ui_integration() -> None:
    cfg = load_config()
    H = np.array(cfg["homography"], dtype=np.float64)
    img_pts = cfg["img_pts_px"]
    pt_xyz = get_pantilt_xyz_cm(cfg)
    cam_xyz = get_camera_xyz_cm(cfg)
    assert cam_xyz[0] == pt_xyz[0]
    assert math.isclose(cam_xyz[1], pt_xyz[1] - 5.0, abs_tol=1e-9)
    assert pt_xyz[2] == 10.0 and cam_xyz[2] == 18.0

    loc = localize_fire(img_pts[2], H, cam_xyz)
    assert math.isclose(loc["x_cm"], float(cfg["world_pts_cm"][2][0]), abs_tol=0.5)
    assert math.isclose(loc["y_cm"], float(cfg["world_pts_cm"][2][1]), abs_tol=0.5)
    assert math.isclose(
        loc["d_floor_cm"],
        math.hypot(loc["x_cm"] - pt_xyz[0], loc["y_cm"] - (pt_xyz[1] - 5.0)),
        abs_tol=1e-6,
    )
    assert math.isclose(loc["d_3d_cm"], math.hypot(loc["d_floor_cm"], 18.0), abs_tol=1e-6)

    ang = compute_pantilt_angles(
        (loc["x_cm"], loc["y_cm"]),
        pt_xyz,
        cfg["pantilt_limits_deg"],
    )
    assert math.isclose(
        ang["d_xy_cm"],
        math.hypot(loc["x_cm"] - pt_xyz[0], loc["y_cm"] - pt_xyz[1]),
        abs_tol=1e-6,
    )
    assert 0.0 <= ang["pan_deg"] <= 180.0 and 0.0 <= ang["tilt_deg"] <= 180.0

    import pyrovision.calibration.ui as ui_mod

    assert ui_mod.localize_fire is localize_fire
    assert ui_mod.compute_pantilt_angles is compute_pantilt_angles


def test_geometry() -> None:
    test_localize()
    test_pantilt()
    test_derived_camera_config()
    test_config_and_ui_integration()
    print("Geometry tests PASSED.")


if __name__ == "__main__":
    test_geometry()
