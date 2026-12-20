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

### 1. Hiệu chuẩn mặt phẳng sàn (chọn 4 điểm mốc `P1–P4`)

```bash
python scripts/calibrate.py
```

- Đợi khoảng 2–3 giây để luồng camera hiển thị.
- Chuyển sang tab **Thông số** nếu cần đổi kích thước vùng sàn (`Rộng X`, `Sâu Y`, `Gốc X₀, Y₀`) hoặc nhập tọa độ đo thước của **Camera** và **Pan-Tilt**, sau đó bấm **Áp dụng & lưu**.
- Ở tab **Hiệu chuẩn**, bấm **`Space`** để tạm dừng hình (nếu cần), nhấp lần lượt 4 góc theo thứ tự **`P1 (dưới-trái) → P2 (dưới-phải) → P3 (trên-phải) → P4 (trên-trái)`**.
- Kiểm tra bản đồ **Góc nhìn từ trên xuống** ở cột phải rồi bấm **Lưu cấu hình** (hoặc **`Enter`**) để ghi `camera_source`, tọa độ điểm mốc và ma trận `homography` vào `configs/config.json`.
- Lần sau chạy không kèm `--source`, chương trình tự dùng lại `camera_source` đã lưu trong `configs/config.json` (nếu bỏ trống sẽ lấy camera mặc định `0`).

### 2. Kiểm tra trực quan Homography & Góc nhìn từ trên xuống

```bash
python scripts/calibrate.py --verify
```

- Rê chuột trên khung Camera hoặc khung **Góc nhìn từ trên xuống** để xem tọa độ sàn `(X, Y) cm` thời gian thực.
- Nhấp chuột trái để ghim các điểm kiểm tra `M1, M2, ...` và đối chiếu với vị trí đo thước thực tế trên sàn.
- Bấm nút **Phóng to** (hoặc phím **`F`**) để phóng rộng bản đồ **Góc nhìn từ trên xuống** sang khung chính.

### 3. Chạy với nguồn hình khác (Webcam / OBS / Ảnh tĩnh)

```bash
python scripts/calibrate.py --source 0            # Webcam / HDMI Capture Card index 0
python scripts/calibrate.py --source 1 --verify   # OBS Virtual Camera (thử 0 hoặc 1)
python scripts/calibrate.py --source floor.jpg    # Ảnh chụp mặt sàn có sẵn
```

### Phím tắt trong giao diện

|    Phím     | Chức năng                                                  |
| :---------: | :--------------------------------------------------------- |
|   `Space`   | Tạm dừng / tiếp tục luồng camera trực tiếp                 |
|     `F`     | Phóng to / thu nhỏ **Góc nhìn từ trên xuống**              |
|     `R`     | Chọn lại 4 điểm mốc (ở tab _Hiệu chuẩn_)                   |
|   `Enter`   | Lưu cấu hình (tab _Hiệu chuẩn_) / Áp dụng (tab _Thông số_) |
|     `C`     | Xóa các điểm kiểm tra đã ghim (ở tab _Kiểm tra_)           |
| `Q` / `Esc` | Đóng cửa sổ                                                |

---

## Chạy kiểm tra tự động

```bash
python tests/test_calibration.py
```

Kết quả đạt chuẩn sẽ in: `Calibration tests PASSED.`
