"""Kiểm tra nhanh mô-đun thu nhận khung hình và tiền xử lý ảnh."""

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyrovision.camera import open_camera, preprocess_frame, resize_frame
from pyrovision.config import load_config


def test_preprocess() -> None:
    cfg = load_config()
    w, h = int(cfg["frame_size"][0]), int(cfg["frame_size"][1])

    # 1. resize_frame: thu nhỏ, phóng to, giữ nguyên kích thước, đầu vào rỗng
    down = resize_frame(np.zeros((1080, 1920, 3), dtype=np.uint8), cfg)
    assert down.shape == (h, w, 3)

    up = resize_frame(np.zeros((180, 320, 3), dtype=np.uint8), cfg)
    assert up.shape == (h, w, 3)

    same_in = np.full((h, w, 3), 42, dtype=np.uint8)
    same_out = resize_frame(same_in, cfg)
    assert np.array_equal(same_out, same_in)

    for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8)):
        try:
            resize_frame(bad, cfg)
            raise AssertionError("Phải báo lỗi với khung hình rỗng.")
        except ValueError:
            pass

    # 2. preprocess_frame: kích thước/kiểu dữ liệu, giảm đỉnh nhiễu Gaussian, ksize=0, ksize chẵn, tham số âm
    spike = np.zeros((h, w, 3), dtype=np.uint8)
    spike[h // 2, w // 2] = (255, 255, 255)
    raw_clean = resize_frame(spike, cfg)
    blurred = preprocess_frame(spike, {**cfg, "blur_ksize": 5, "blur_sigma": 0.0})
    assert blurred.shape == (h, w, 3) and blurred.dtype == np.uint8
    assert int(blurred.max()) < int(raw_clean.max()), "GaussianBlur phải làm giảm đỉnh nhiễu xung."

    no_blur = preprocess_frame(spike, {**cfg, "blur_ksize": 0, "blur_sigma": 0.0})
    assert np.array_equal(no_blur, raw_clean)

    even_blur = preprocess_frame(spike, {**cfg, "blur_ksize": 4, "blur_sigma": 0.0})
    assert np.array_equal(even_blur, blurred)

    for bad_cfg in ({**cfg, "blur_ksize": -1}, {**cfg, "blur_sigma": -0.5}):
        try:
            preprocess_frame(spike, bad_cfg)
            raise AssertionError("Phải báo lỗi với blur_ksize hoặc blur_sigma âm.")
        except ValueError:
            pass

    # 3. open_camera: đọc tệp video và báo lỗi với đường dẫn không tồn tại
    with tempfile.TemporaryDirectory() as tmpdir:
        avi_path = Path(tmpdir) / "sample.avi"
        writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
        assert writer.isOpened(), "Không tạo được video mẫu MJPG để kiểm tra open_camera."
        frame_a = np.full((240, 320, 3), 80, dtype=np.uint8)
        frame_b = np.full((240, 320, 3), 160, dtype=np.uint8)
        writer.write(frame_a)
        writer.write(frame_b)
        writer.release()

        cap = open_camera(str(avi_path))
        try:
            ok, vid_frame = cap.read()
            assert ok and vid_frame is not None
            out = preprocess_frame(vid_frame, cfg)
            assert out.shape == (h, w, 3) and out.dtype == np.uint8
        finally:
            cap.release()

    try:
        open_camera("non_existent_video_file_12345.avi")
        raise AssertionError("Phải báo RuntimeError khi mở nguồn không tồn tại.")
    except RuntimeError:
        pass

    print("Preprocess tests PASSED.")


if __name__ == "__main__":
    test_preprocess()
