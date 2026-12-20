"""Thu nhận khung hình camera (Sony A6400 qua FFmpeg DirectShow hoặc OpenCV) và tiền xử lý ảnh."""

import subprocess

import cv2
import numpy as np

SONY_DEVICE = "Sony Camera (Imaging Edge)"


class FFmpegCamera:
    """Đọc luồng DirectShow MJPEG qua FFmpeg (tránh lỗi màn hình đen của OpenCV với Sony IEW)."""

    def __init__(self, device: str = SONY_DEVICE, width: int = 1024, height: int = 576, fps: int = 30):
        self.w, self.h = width, height
        self.nbytes = width * height * 3
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-fflags", "nobuffer", "-flags", "low_delay",
            "-f", "dshow", "-vcodec", "mjpeg", "-video_size", f"{width}x{height}", "-framerate", str(fps),
            "-i", f"video={device}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self) -> tuple[bool, np.ndarray | None]:
        buf = self.proc.stdout.read(self.nbytes)
        if len(buf) != self.nbytes:
            return False, None
        return True, np.frombuffer(buf, np.uint8).reshape((self.h, self.w, 3)).copy()

    def release(self) -> None:
        if self.proc.stdout is not None:
            self.proc.stdout.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def open_camera(source: str | int):
    """Mở camera hoặc tệp video: 'sony', 'dshow:<tên>' qua FFmpeg; chỉ số camera qua OpenCV DSHOW; đường dẫn tệp video."""
    s = str(source).strip()
    if s.lower() == "sony":
        return FFmpegCamera(SONY_DEVICE)
    if s.lower().startswith("dshow:"):
        return FFmpegCamera(s.split(":", 1)[1])
    cap = cv2.VideoCapture(int(s), cv2.CAP_DSHOW) if s.isdigit() else cv2.VideoCapture(s)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn camera/video: {source}.")
    return cap


def resize_frame(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Chuẩn hóa kích thước khung hình về frame_size trong cấu hình."""
    if frame is None or frame.size == 0:
        raise ValueError("Khung hình đầu vào rỗng.")
    w, h = int(cfg["frame_size"][0]), int(cfg["frame_size"][1])
    if w <= 0 or h <= 0:
        raise ValueError("Kích thước frame_size phải lớn hơn 0.")
    if (frame.shape[1], frame.shape[0]) == (w, h):
        return frame
    interp = cv2.INTER_AREA if (frame.shape[1] > w or frame.shape[0] > h) else cv2.INTER_LINEAR
    return cv2.resize(frame, (w, h), interpolation=interp)


def preprocess_frame(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Tiền xử lý khung hình: chuẩn hóa kích thước và làm mượt Gaussian."""
    clean = resize_frame(frame, cfg)
    k = int(cfg.get("blur_ksize", 5))
    sigma = float(cfg.get("blur_sigma", 0.0))
    if k < 0 or sigma < 0.0:
        raise ValueError("blur_ksize và blur_sigma phải không âm.")
    if k <= 1:
        return clean
    k = k | 1
    return cv2.GaussianBlur(clean, (k, k), sigma)
