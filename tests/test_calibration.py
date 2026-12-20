"""Kiểm tra nhanh mô-đun hiệu chuẩn Homography và góc nhìn từ trên xuống."""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyrovision.calibration import build_bev_transform, build_rect_world_pts, compute_homography, pixel_to_world
from pyrovision.camera import resize_frame
from pyrovision.config import load_config


def test_calibration() -> None:
    world = build_rect_world_pts(50.0, 50.0)
    assert world == [[0.0, 0.0], [50.0, 0.0], [50.0, 50.0], [0.0, 50.0]]
    assert build_rect_world_pts(100.0, 80.0, 10.0, 20.0) == [
        [10.0, 20.0], [110.0, 20.0], [110.0, 100.0], [10.0, 100.0]
    ]
    H_true = np.array([[0.25, 0.0, -30.0], [0.0, -0.35, 210.0], [0.0, -0.0005, 1.0]])
    H_inv = np.linalg.inv(H_true)
    img_pts = cv2.perspectiveTransform(np.array(world, dtype=np.float64).reshape(-1, 1, 2), H_inv).reshape(-1, 2).tolist()

    H_est, err = compute_homography(img_pts, world)
    assert err < 1e-4, f"Sai số chiếu quá lớn: {err}"

    mid_px = cv2.perspectiveTransform(np.array([[[25.0, 25.0]]], dtype=np.float64), H_inv)[0, 0]
    mid_cm = pixel_to_world(mid_px[0], mid_px[1], H_est)
    assert np.allclose(mid_cm, [25.0, 25.0], atol=1e-3), f"Chiếu lệch: {mid_cm}"

    bev = build_bev_transform(world, H_est, size_px=288, pad_px=28)
    bx, by = bev["world_to_bev"](25.0, 25.0)
    wx, wy = bev["bev_to_world"](bx, by)
    assert np.allclose([wx, wy], [25.0, 25.0], atol=1e-6), f"BEV đổi ngược lệch: {(wx, wy)}"

    bev_asym = build_bev_transform(world, H_est, size_px=356, pad_px=(44, 24, 16, 40), height_px=260)
    assert bev_asym["size"] == (356, 260)
    abx, aby = bev_asym["world_to_bev"](25.0, 25.0)
    awx, awy = bev_asym["bev_to_world"](abx, aby)
    assert np.allclose([awx, awy], [25.0, 25.0], atol=1e-6), f"BEV lề bất đối xứng lệch: {(awx, awy)}"

    try:
        compute_homography(img_pts[:3], world[:3])
        raise AssertionError("Phải báo lỗi khi số điểm < 4")
    except ValueError:
        pass

    cfg = load_config()
    assert isinstance(cfg.get("camera_source"), str) and cfg["camera_source"]
    dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
    out = resize_frame(dummy, cfg)
    assert (out.shape[1], out.shape[0]) == tuple(cfg["frame_size"])
    print("Calibration tests PASSED.")


if __name__ == "__main__":
    test_calibration()
