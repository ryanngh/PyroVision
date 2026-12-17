"""Thu nhan khung hinh camera (Sony A6400 qua FFmpeg DSHOW hoac OpenCV) va chuan hoa anh."""

import subprocess

import cv2
import numpy as np

SONY_DEVICE = "Sony Camera (Imaging Edge)"


class FFmpegCamera:
    """Doc luong DirectShow MJPEG qua ffmpeg (fix loi man hinh den cua OpenCV voi Sony IEW)."""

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
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def open_camera(source: str):
    """Mo camera: 'sony' hoac 'dshow:<ten>' dung ffmpeg; so nguyen dung OpenCV DSHOW."""
    if source.lower() == "sony":
        return FFmpegCamera(SONY_DEVICE)
    if source.lower().startswith("dshow:"):
        return FFmpegCamera(source.split(":", 1)[1])
    cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc camera index {source}.")
    return cap


def undistort_and_resize(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Khu meo (neu da co K, dist) roi resize ve frame_size dung thu tu Hinh 3.3."""
    if cfg.get("camera_matrix") and cfg.get("dist_coeffs"):
        K = np.array(cfg["camera_matrix"], dtype=np.float64)
        dist = np.array(cfg["dist_coeffs"], dtype=np.float64)
        frame = cv2.undistort(frame, K, dist)
    w, h = int(cfg["frame_size"][0]), int(cfg["frame_size"][1])
    if (frame.shape[1], frame.shape[0]) == (w, h):
        return frame
    return cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
