# PyroVision

Hệ thống giám sát, phát hiện và định vị chân đám cháy trên mặt phẳng sàn ứng dụng thị giác máy tính (OpenCV + Homography) kết hợp điều khiển cụm Pan–Tilt qua ESP32.

---

## Cấu trúc thư mục

```text
PyroVision/
├── configs/
│   └── config.json                      # Nguồn camera (`camera_source`), khung hình, vùng sàn (cm), vị trí thiết bị & ma trận Homography
├── docs/
│   └── homography_chi_tiet.md           # Giải thích toán học Homography (DLT, SVD, RANSAC, Bird's-Eye View) & Q&A bảo vệ
├── scripts/
│   └── calibrate.py                     # CLI khởi chạy công cụ hiệu chuẩn & kiểm tra mặt phẳng sàn
├── src/
│   └── pyrovision/
│       ├── __init__.py
│       ├── config.py                    # Đọc/ghi cấu hình JSON (load_config, save_config)
│       ├── camera/
│       │   ├── __init__.py
│       │   └── capture.py               # Thu luồng camera qua FFmpeg DirectShow hoặc OpenCV, chuẩn hóa kích thước & làm mượt ảnh
│       └── calibration/
│           ├── __init__.py
│           ├── homography.py            # Tính ma trận Homography, đổi tọa độ pixel <-> sàn (cm) & dựng biến đổi Bird's-Eye View
│           └── ui.py                    # Giao diện desktop hợp nhất (Hiệu chuẩn · Kiểm tra · Thông số)
├── tests/
│   └── test_calibration.py              # Tự kiểm tra toán học Homography, Bird's-Eye View & chuẩn hóa khung hình
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Yêu cầu môi trường

- **Hệ điều hành:** Windows 10 / 11
- **Python:** 3.11+
- **Thư viện Python:** `opencv-python`, `numpy`, `pillow` (và `tkinter` có sẵn trong Python)
- **Kết nối camera:** Hỗ trợ webcam/HDMI Capture Card/OBS Virtual Camera trực tiếp qua OpenCV (`--source 0`/`1`), hoặc đọc luồng DirectShow qua **FFmpeg** (`ffmpeg` có trong `PATH`, dùng cho các driver webcam ảo như Imaging Edge Webcam).

### Cài đặt thư viện

```bash
git clone https://github.com/ryanngh/PyroVision
cd PyroVision
python -m pip install -r requirements.txt
```

---

## Hướng dẫn chạy

### 1. Chọn nguồn camera (`--source`)

```bash
python scripts/calibrate.py                         # Dùng lại camera_source đã lưu trong config.json (mặc định 0)
python scripts/calibrate.py --source 0              # Webcam laptop / camera mặc định
python scripts/calibrate.py --source 1              # Camera rời / OBS Virtual Camera (thử 0, 1, 2...)
python scripts/calibrate.py --source sony           # Sony A6400 qua Imaging Edge Webcam (cần FFmpeg)
python scripts/calibrate.py --source "dshow:<tên>"  # Thiết bị DirectShow khác (cần FFmpeg)
python scripts/calibrate.py --source test.jpg       # Ảnh tĩnh hoặc file video (ví dụ clip.mp4)
```

Tùy chọn thêm:
- `--verify`: mở thẳng chế độ **Kiểm tra** tọa độ.
- `--config <path>`: chọn file cấu hình khác (mặc định `configs/config.json`).

### 2. Bắt đầu nhanh

1. Chạy lệnh trên với `--source` phù hợp (đợi 2–3 giây để lên hình).
2. Vào **Hiệu chuẩn → Mặt sàn**, chọn lần lượt 4 góc **`P1 (dưới-trái) → P2 (dưới-phải) → P3 (trên-phải) → P4 (trên-trái)`** rồi bấm **Lưu cấu hình** (hoặc **`Enter`**).
3. Chuyển các tab ở thanh bên trái (`Tổng quan`, `Tiền xử lý`, `Tách lửa`, `Cấu hình`) để kiểm tra và chỉnh tham số; phím tắt hiển thị sẵn ở thanh đáy cửa sổ.

> **Lưu ý:** Nếu đổi kích thước vùng sàn hoặc tọa độ **Camera / Pan-Tilt**, chỉnh ở tab **Cấu hình** rồi bấm **Áp dụng & lưu**.

---

## Chạy kiểm tra tự động

```bash
python tests/test_calibration.py
```

Kết quả đạt chuẩn sẽ in: `Calibration tests PASSED.`
