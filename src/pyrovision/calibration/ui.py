"""Giao diện hiệu chuẩn mặt phẳng sàn, kiểm tra Homography và tiền xử lý ảnh cho PyroVision."""

from __future__ import annotations

import ctypes
import math
import threading
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

from pyrovision.camera import preprocess_frame, resize_frame
from pyrovision.config import (
    CAMERA_Y_OFFSET_CM,
    CAMERA_Z_CM,
    DEFAULT_CONFIG,
    PANTILT_Z_CM,
    get_camera_xyz_cm,
    get_pantilt_xy_cm,
    get_pantilt_xyz_cm,
    load_config,
    save_config,
    set_pantilt_xy_cm,
)
from pyrovision.control import (
    SerialBridge,
    compute_pantilt_angles,
    list_serial_ports,
    localize_fire,
)
from pyrovision.detection import (
    DEFAULT_CLOSE_KSIZE,
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_CORE_V_MIN,
    DEFAULT_HSV,
    DEFAULT_MEDIAN_WINDOW,
    DEFAULT_MIN_AREA,
    DEFAULT_MORPH_KSIZE,
    DEFAULT_OPEN_KSIZE,
    FireTracker,
    find_fire_target,
    segment_fire,
)

from .homography import (
    build_bev_transform,
    build_rect_world_pts,
    compute_homography,
    open_source,
    pixel_to_world,
    project_world_to_pixel,
)

# Bảng màu Graphite Dark (nền trung tính than chì + 1 màu nhấn cam PyroVision)
BG_DEEP = "#0f0f10"
BG_PAGE = "#141415"
BG_CARD = "#19191b"
BG_SUB = "#161618"
BG_RAISED = "#232325"
BG_HOVER = "#2d2d31"
BG_RAIL_ACTIVE = "#221915"
BORDER = "#29292e"
BORDER_STRONG = "#36363d"

TEXT_PRIMARY = "#ededed"
TEXT_SECONDARY = "#a1a1a6"
TEXT_MUTED = "#85858b"
TEXT_DISABLED = "#5a5a62"

ACCENT = "#f97316"
ACCENT_SOFT = "#fb923c"
PROBE = "#38bdf8"
POSITIVE = "#4cc38a"
WARNING = "#e5a93c"
NEGATIVE = "#e5484d"

# Màu BGR tương ứng cho lớp phủ OpenCV (cam hổ phách cho khung & lưới sàn)
BGR_ACCENT = (22, 115, 249)       # #f97316
BGR_GRID = (60, 146, 251)         # #fb923c
BGR_POSITIVE = (138, 195, 76)     # #4cc38a
BGR_WARNING = (60, 169, 229)      # #e5a93c

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"

CAM_DISP_W, CAM_DISP_H = 864, 486
STAGE_H = 504
CAM_MINI_W, CAM_MINI_H = 336, 189
BEV_W, BEV_H = 356, 260
BEV_PAD = (44, 24, 16, 40)
BEV_LARGE_W, BEV_LARGE_H = CAM_DISP_W, STAGE_H
BEV_LARGE_PAD = (68, 38, 28, 56)
TEAM_IMAGE_PATH = Path(__file__).resolve().parents[1] / "assets" / "team_members.png"


def _grid_step(span: float) -> float:
    """Chọn bước lưới (cm) gọn gàng theo kích thước vùng sàn để không chồng chữ."""
    if span <= 30:
        return 5.0
    if span <= 100:
        return 10.0
    if span <= 220:
        return 20.0
    if span <= 500:
        return 50.0
    return 100.0


def _fmt_input(val: float) -> str:
    return f"{val:.0f}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}"


def _polygon_area(pts: list[list[float]]) -> float:
    arr = np.array(pts, dtype=np.float64)
    x, y = arr[:, 0], arr[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _enable_windows_polish(root: tk.Tk) -> None:
    """Bật DPI rõ nét và thanh tiêu đề tối trên Windows 10/11 (bỏ qua nếu không hỗ trợ)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        val = ctypes.c_int(1)
        for attr in (20, 19):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                hwnd, attr, ctypes.byref(val), ctypes.sizeof(val)
            )
    except Exception:
        pass


class _CameraReader:
    """Đọc luồng camera trên luồng nền để giao diện không bị khựng khi A6400 khởi động."""

    def __init__(self, source: str, cfg: dict):
        self.cfg = cfg
        self.cap, self.static_frame = open_source(source, cfg)
        self.is_live = self.cap is not None
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = self.static_frame
        self._running = self.is_live
        self._thread: threading.Thread | None = None
        if self.is_live:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while self._running and self.cap is not None:
            ok, raw = self.cap.read()
            if ok and raw is not None:
                frame = resize_frame(raw, self.cfg)
                with self._lock:
                    self._latest = frame

    def get_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    def close(self) -> None:
        self._running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class CalibrationApp:
    """Cửa sổ hợp nhất hiệu chuẩn 4 điểm mốc, kiểm tra tọa độ, tiền xử lý và cấu hình."""

    def __init__(
        self,
        source: str | None = None,
        cfg_path: Path = DEFAULT_CONFIG,
        initial_mode: str = "calibrate",
    ):
        self.cfg_path = Path(cfg_path)
        self.cfg = load_config(self.cfg_path)
        self.source = str(source) if source is not None else str(self.cfg.get("camera_source") or "0")
        self.world_pts: list[list[float]] = self.cfg["world_pts_cm"]
        self.n_pts = len(self.world_pts)
        self.frame_w, self.frame_h = int(self.cfg["frame_size"][0]), int(self.cfg["frame_size"][1])

        self.reader = _CameraReader(self.source, self.cfg)
        self.frame_base: np.ndarray | None = self.reader.get_frame()

        self.saved_H: np.ndarray | None = (
            np.array(self.cfg["homography"], dtype=np.float64)
            if self.cfg.get("homography")
            else None
        )
        self.preview_H: np.ndarray | None = None
        self.preview_err: float | None = None

        self.mode = "calibrate"
        self.cal_sub = "verify" if (initial_mode == "verify" and self.saved_H is not None) else "floor"  # "floor" | "verify"
        self.bev_expanded = False
        self.prep_view = "wipe"  # "wipe" | "blur" | "raw"
        self._last_pipeline: dict | None = None
        self.wipe_ratio = 0.5
        self.blur_ksize = int(self.cfg.get("blur_ksize", 5))
        self.blur_sigma = float(self.cfg.get("blur_sigma", 0.0))
        self.fire_view = "overlay"  # "overlay" | "mask" | "hsv"
        self.hsv: dict[str, int] = {k: int(v) for k, v in {**DEFAULT_HSV, **(self.cfg.get("hsv") or {})}.items()}
        self.morph_ksize = int(self.cfg.get("close_ksize", self.cfg.get("morph_ksize", DEFAULT_CLOSE_KSIZE)))
        self.open_ksize = int(self.cfg.get("open_ksize", DEFAULT_OPEN_KSIZE))
        self.core_v_min = int(self.cfg.get("core_v_min", DEFAULT_CORE_V_MIN))
        self.min_area = int(self.cfg.get("min_area", DEFAULT_MIN_AREA))
        self.median_window = int(self.cfg.get("median_window", DEFAULT_MEDIAN_WINDOW))
        self.confirm_frames = int(self.cfg.get("confirm_frames", DEFAULT_CONFIRM_FRAMES))
        self.fire_tracker = FireTracker(self.median_window, self.confirm_frames)
        self.uart = SerialBridge()
        self.uart_port = ""
        pan_home, tilt_home = self._uart_home_angles()
        self._last_cmd_angles = (pan_home, tilt_home)
        self.ctrl_mode = "auto"  # "auto" | "manual"
        self.manual_pan = int(round(pan_home))
        self.manual_tilt = int(round(min(150.0, tilt_home)))
        self.manual_pump = False

        self.paused = False
        self.clicks: list[list[float]] = []
        self.pins_cm: list[tuple[float, float]] = []
        self.hover_cam_px: tuple[float, float] | None = None
        self.hover_cm: tuple[float, float] | None = None

        self._cam_photo: ImageTk.PhotoImage | None = None
        self._bev_photo: ImageTk.PhotoImage | None = None
        self._prep_photo: ImageTk.PhotoImage | None = None
        self._fire_photo: ImageTk.PhotoImage | None = None
        self._team_photo: ImageTk.PhotoImage | None = None
        self._closed = False

        self.root = tk.Tk()
        self.root.title("PyroVision — Giám sát & Định vị đám cháy")
        self.root.configure(bg=BG_PAGE)
        self.root.resizable(False, False)
        _enable_windows_polish(self.root)

        self._build_layout()
        self._bind_events()
        self._center_window(1348, 720)
        self._switch_mode(self.mode)
        self._set_status(self._initial_status_text())
        self._tick()

    def _center_window(self, w: int, h: int) -> None:
        self.root.update_idletasks()
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        x = max((sw - w) // 2, 0)
        y = max((sh - h) // 2 - 16, 0)
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def _source_label(self) -> str:
        low = self.source.lower()
        if low == "sony":
            return "Camera Sony A6400"
        if low.startswith("dshow:"):
            return self.source.split(":", 1)[1]
        if self.source.isdigit():
            return f"Camera số {self.source}"
        return Path(self.source).name

    def _initial_status_text(self) -> str:
        rel = self.cfg_path.name
        if self.saved_H is not None:
            return f"Đã nạp cấu hình {rel} · Ma trận Homography sẵn sàng"
        return f"Đã nạp {rel} · Chưa có ma trận Homography"

    def _blur_summary_text(self) -> str:
        if self.blur_ksize <= 1:
            return "Tắt lọc"
        k = self.blur_ksize | 1
        return f"Gaussian {k}×{k}"

    def _morph_summary_text(self) -> str:
        if self.morph_ksize <= 1:
            return "Tắt"
        ko = self.open_ksize | 1 if self.open_ksize > 1 else 0
        kc = self.morph_ksize | 1
        return f"O{ko}·C{kc}" if ko else f"C{kc}"

    def _hsv_range_text(self) -> str:
        h0, h1 = self.hsv["h_min"], self.hsv["h_max"]
        suffix = " (vòng đỏ)" if h0 > h1 else ""
        return f"H {h0}–{h1}{suffix}"

    # ------------------------------------------------------------------
    # Dựng bố cục theo lưới 4px (Thanh điều hướng trái + Graphite Dark)
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        # Thanh điều hướng dọc bên trái (72 px)
        self._build_nav_rail()
        tk.Frame(self.root, bg=BORDER, width=1).pack(side="left", fill="y")

        # Khung nội dung chính bên phải thanh điều hướng
        workspace = tk.Frame(self.root, bg=BG_PAGE)
        workspace.pack(side="left", fill="both", expand=True)

        # 1) Thanh tiêu đề trên cùng (56px)
        header = tk.Frame(workspace, bg=BG_DEEP, height=56)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        brand = tk.Frame(header, bg=BG_DEEP)
        brand.pack(side="left", padx=(20, 0), fill="y")

        tk.Label(
            brand, text="PyroVision", bg=BG_DEEP, fg=TEXT_PRIMARY,
            font=(FONT_UI, -15, "bold"),
        ).pack(side="left")
        tk.Label(
            brand, text="/", bg=BG_DEEP, fg=TEXT_DISABLED,
            font=(FONT_UI, -14),
        ).pack(side="left", padx=8)
        self.lbl_header_section = tk.Label(
            brand, text="Hiệu chuẩn mặt phẳng sàn", bg=BG_DEEP, fg=TEXT_SECONDARY,
            font=(FONT_UI, -13),
        )
        self.lbl_header_section.pack(side="left")

        # Bộ chuyển tab con cho mục Hiệu chuẩn (Mặt sàn / Kiểm tra), Tiền xử lý & Tách lửa/Dashboard
        self.cal_seg_outer = tk.Frame(
            header, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1
        )
        self.cal_seg_btns: list[tuple[str, tk.Label]] = []
        for key, title in (("floor", "Mặt sàn"), ("verify", "Kiểm tra")):
            btn = self._make_segment_button(
                self.cal_seg_outer, title, lambda k=key: self._set_cal_sub(k)
            )
            btn.pack(side="left", padx=2, pady=4)
            self.cal_seg_btns.append((key, btn))

        self.prep_seg_outer = tk.Frame(
            header, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1
        )
        self.prep_seg_btns: list[tuple[str, tk.Label]] = []
        for key, title in (("wipe", "So sánh"), ("blur", "Sau lọc"), ("raw", "Ảnh gốc")):
            btn = self._make_segment_button(
                self.prep_seg_outer, title, lambda k=key: self._set_prep_view(k)
            )
            btn.pack(side="left", padx=2, pady=4)
            self.prep_seg_btns.append((key, btn))

        self.fire_seg_outer = tk.Frame(
            header, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1
        )
        self.fire_seg_btns: list[tuple[str, tk.Label]] = []
        for key, title in (("overlay", "Lớp phủ"), ("mask", "Fire Mask"), ("hsv", "HSV thô")):
            btn = self._make_segment_button(
                self.fire_seg_outer, title, lambda k=key: self._set_fire_view(k)
            )
            btn.pack(side="left", padx=2, pady=4)
            self.fire_seg_btns.append((key, btn))

        # Trạng thái luồng + nút tạm dừng bên phải
        right_hdr = tk.Frame(header, bg=BG_DEEP)
        right_hdr.pack(side="right", padx=(0, 20), fill="y")

        self.status_dot = tk.Canvas(right_hdr, width=10, height=10, bg=BG_DEEP, highlightthickness=0)
        self.status_dot.pack(side="left", padx=(0, 6), pady=23)
        self._status_oval = self.status_dot.create_oval(2, 2, 8, 8, fill=POSITIVE, outline="")

        self.lbl_stream_state = tk.Label(
            right_hdr, text="Trực tiếp", bg=BG_DEEP, fg=TEXT_SECONDARY,
            font=(FONT_UI, -12),
        )
        self.lbl_stream_state.pack(side="left", padx=(0, 16))

        self.btn_pause = self._make_button(
            right_hdr, "Tạm dừng", self._toggle_pause, primary=False, width=96, height=32
        )
        self.btn_pause.pack(side="left", pady=12)
        if not self.reader.is_live:
            self.lbl_stream_state.configure(text="Ảnh tĩnh")
            self.status_dot.itemconfig(self._status_oval, fill=TEXT_MUTED)
            self._set_button_enabled(self.btn_pause, False)

        tk.Frame(workspace, bg=BORDER, height=1).pack(fill="x", side="top")

        # 2) Thanh chân trang (40px) — pack trước body để luôn bám đáy
        footer = tk.Frame(workspace, bg=BG_DEEP, height=40)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        tk.Frame(workspace, bg=BORDER, height=1).pack(fill="x", side="bottom")

        self.lbl_footer_status = tk.Label(
            footer, text="", bg=BG_DEEP, fg=TEXT_SECONDARY, font=(FONT_UI, -12), anchor="w"
        )
        self.lbl_footer_status.pack(side="left", padx=(20, 0), fill="y")

        self.keycap_bar = tk.Frame(footer, bg=BG_DEEP)
        self.keycap_bar.pack(side="right", padx=(0, 20), fill="y")

        # 3) Vùng làm việc chính (padding 16px, 2 cột cao bằng nhau 592px)
        body = tk.Frame(workspace, bg=BG_PAGE)
        body.pack(fill="both", expand=True, padx=16, pady=16)

        # Cột trái: Khung chính (866 × 592)
        self.cam_card = tk.Frame(
            body, bg=BG_CARD, width=CAM_DISP_W + 2, height=592,
            highlightbackground=BORDER, highlightthickness=1,
        )
        cam_card = self.cam_card
        cam_card.pack(side="left", fill="y")
        cam_card.pack_propagate(False)

        cam_hdr = tk.Frame(cam_card, bg=BG_CARD, height=40)
        cam_hdr.pack(fill="x")
        cam_hdr.pack_propagate(False)
        self.lbl_main_title = tk.Label(
            cam_hdr, text=self._source_label(), bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        )
        self.lbl_main_title.pack(side="left", padx=16)

        self.btn_collapse_bev = self._make_button(
            cam_hdr, "Thu nhỏ", self._toggle_bev_expand, primary=False, width=72, height=24
        )
        self.btn_collapse_bev._lbl.configure(font=(FONT_UI, -11))  # type: ignore[attr-defined]
        self.lbl_main_meta = tk.Label(
            cam_hdr, text=f"{self.frame_w} × {self.frame_h} px", bg=BG_CARD, fg=TEXT_MUTED,
            font=(FONT_MONO, -12),
        )
        self.lbl_main_meta.pack(side="right", padx=16)

        # Thanh điều khiển UART ESP32 gọn nhẹ (chỉ hiện ở Tổng quan & Tách lửa)
        self.uart_bar = tk.Frame(cam_hdr, bg=BG_CARD)
        self.uart_dot = tk.Canvas(self.uart_bar, width=10, height=10, bg=BG_CARD, highlightthickness=0)
        self.uart_dot.pack(side="left", padx=(0, 6))
        self._uart_oval = self.uart_dot.create_oval(2, 2, 8, 8, fill=TEXT_MUTED, outline="")
        tk.Label(
            self.uart_bar, text="ESP32", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -11, "bold")
        ).pack(side="left", padx=(0, 8))
        self.btn_uart_port = self._make_button(
            self.uart_bar, "Chọn COM ▾", self._pick_uart_port, primary=False, width=104, height=24
        )
        self.btn_uart_port._lbl.configure(font=(FONT_MONO, -11))  # type: ignore[attr-defined]
        self.btn_uart_port.pack(side="left", padx=(0, 6))
        self.btn_uart_toggle = self._make_button(
            self.uart_bar, "Kết nối", self._toggle_uart, primary=False, width=76, height=24
        )
        self.btn_uart_toggle._lbl.configure(font=(FONT_UI, -11))  # type: ignore[attr-defined]
        self.btn_uart_toggle.pack(side="left")
        tk.Frame(cam_card, bg=BORDER, height=1).pack(fill="x")

        self.main_stage = tk.Frame(cam_card, bg=BG_DEEP, width=CAM_DISP_W, height=STAGE_H)
        self.main_stage.pack()
        self.main_stage.pack_propagate(False)

        self.cam_canvas = tk.Canvas(
            self.main_stage, width=CAM_DISP_W, height=CAM_DISP_H, bg=BG_DEEP,
            highlightthickness=0, cursor="crosshair",
        )
        self.cam_canvas.pack(pady=9)

        self.bev_large_canvas = tk.Canvas(
            self.main_stage, width=BEV_LARGE_W, height=BEV_LARGE_H, bg=BG_DEEP,
            highlightthickness=0, cursor="crosshair",
        )

        self.prep_canvas = tk.Canvas(
            self.main_stage, width=CAM_DISP_W, height=CAM_DISP_H, bg=BG_DEEP,
            highlightthickness=0, cursor="sb_h_double_arrow",
        )

        self.fire_canvas = tk.Canvas(
            self.main_stage, width=CAM_DISP_W, height=CAM_DISP_H, bg=BG_DEEP,
            highlightthickness=0, cursor="arrow",
        )

        tk.Frame(cam_card, bg=BORDER, height=1).pack(fill="x")
        cam_meta = tk.Frame(cam_card, bg=BG_SUB, height=46)
        cam_meta.pack(fill="x", side="bottom")
        cam_meta.pack_propagate(False)

        # Thanh thông số đáy khung chính (chế độ thường vs tiền xử lý)
        self.cam_meta_norm = tk.Frame(cam_meta, bg=BG_SUB)
        self.cam_meta_norm.pack(fill="both", expand=True)
        tk.Label(
            self.cam_meta_norm, text="Tọa độ sàn", bg=BG_SUB, fg=TEXT_MUTED, font=(FONT_UI, -12)
        ).pack(side="left", padx=(16, 12))
        self.lbl_hover_world = tk.Label(
            self.cam_meta_norm, text="X   —      Y   —", bg=BG_SUB, fg=TEXT_PRIMARY,
            font=(FONT_MONO, -13), anchor="w",
        )
        self.lbl_hover_world.pack(side="left")
        self.lbl_hover_px = tk.Label(
            self.cam_meta_norm, text="Điểm ảnh   —", bg=BG_SUB, fg=TEXT_MUTED,
            font=(FONT_MONO, -12), anchor="e",
        )
        self.lbl_hover_px.pack(side="right", padx=16)

        self.cam_meta_prep = tk.Frame(cam_meta, bg=BG_SUB)
        tk.Label(
            self.cam_meta_prep, text="Tiền xử lý", bg=BG_SUB, fg=TEXT_MUTED, font=(FONT_UI, -12)
        ).pack(side="left", padx=(16, 12))
        self.lbl_prep_meta_val = tk.Label(
            self.cam_meta_prep, text="", bg=BG_SUB, fg=PROBE, font=(FONT_MONO, -13), anchor="w"
        )
        self.lbl_prep_meta_val.pack(side="left")
        self.lbl_prep_meta_hint = tk.Label(
            self.cam_meta_prep, text="Kéo vạch xanh trên ảnh để so sánh trước/sau",
            bg=BG_SUB, fg=TEXT_MUTED, font=(FONT_UI, -11), anchor="e",
        )
        self.lbl_prep_meta_hint.pack(side="right", padx=16)

        self.cam_meta_fire = tk.Frame(cam_meta, bg=BG_SUB)
        tk.Label(
            self.cam_meta_fire, text="Phân vùng lửa", bg=BG_SUB, fg=TEXT_MUTED, font=(FONT_UI, -12)
        ).pack(side="left", padx=(16, 12))
        self.lbl_fire_meta_val = tk.Label(
            self.cam_meta_fire, text="", bg=BG_SUB, fg=PROBE, font=(FONT_MONO, -13), anchor="w"
        )
        self.lbl_fire_meta_val.pack(side="left")
        self.lbl_fire_pixels = tk.Label(
            self.cam_meta_fire, text="0 px (0.00%)", bg=BG_SUB, fg=TEXT_MUTED,
            font=(FONT_MONO, -12), anchor="e",
        )
        self.lbl_fire_pixels.pack(side="right", padx=16)

        # Cột phải: Bản đồ tọa độ sàn + Bảng thao tác (360 × 592)
        self.side_col = tk.Frame(body, bg=BG_PAGE, width=360)
        side = self.side_col
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        self.side_main = tk.Frame(side, bg=BG_PAGE, width=360, height=592)
        self.side_main.pack_propagate(False)

        # Thẻ trên: Bản đồ tọa độ sàn (360 × 352)
        bev_card = tk.Frame(
            self.side_main, bg=BG_CARD, width=360, height=352,
            highlightbackground=BORDER, highlightthickness=1,
        )
        bev_card.pack(fill="x")
        bev_card.pack_propagate(False)

        bev_hdr = tk.Frame(bev_card, bg=BG_CARD, height=40)
        bev_hdr.pack(fill="x")
        bev_hdr.pack_propagate(False)
        self.lbl_side_title = tk.Label(
            bev_hdr, text="Bản đồ tọa độ sàn", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        )
        self.lbl_side_title.pack(side="left", padx=(16, 0))
        self.btn_expand_bev = self._make_button(
            bev_hdr, "Phóng to", self._toggle_bev_expand, primary=False, width=72, height=24
        )
        self.btn_expand_bev._lbl.configure(font=(FONT_UI, -11))  # type: ignore[attr-defined]
        self.btn_expand_bev.pack(side="right", padx=(0, 12), pady=8)
        self.lbl_bev_span = tk.Label(
            bev_hdr, text="", bg=BG_CARD, fg=TEXT_SECONDARY,
            font=(FONT_MONO, -11),
        )
        self.lbl_bev_span.pack(side="right", padx=(0, 10))
        self._update_bev_span_label()
        tk.Frame(bev_card, bg=BORDER, height=1).pack(fill="x")

        self.bev_wrap = tk.Frame(bev_card, bg=BG_DEEP)
        self.bev_wrap.pack(fill="both", expand=True)
        self.bev_canvas = tk.Canvas(
            self.bev_wrap, width=BEV_W, height=BEV_H, bg=BG_DEEP,
            highlightthickness=0, cursor="crosshair",
        )
        self.bev_canvas.pack(pady=0)

        self.bev_hud_sep = tk.Frame(self.bev_wrap, bg=BORDER, height=1)
        self.bev_hud_sep.pack(fill="x")
        self.bev_hud = tk.Frame(self.bev_wrap, bg=BG_SUB, height=48)
        self.bev_hud.pack(fill="x")
        self.bev_hud.pack_propagate(False)
        self.lbl_bev_x, self.lbl_bev_y = self._build_bev_hud_cols(self.bev_hud)

        self.cam_mini_canvas = tk.Canvas(
            self.bev_wrap, width=CAM_MINI_W, height=CAM_MINI_H, bg=BG_DEEP,
            highlightbackground=BORDER, highlightthickness=1, cursor="crosshair",
        )

        # Thẻ dưới: Bảng điểm mốc / Điểm kiểm tra (360 × 224)
        self.ctrl_card = tk.Frame(
            self.side_main, bg=BG_CARD, width=360, height=224,
            highlightbackground=BORDER, highlightthickness=1,
        )
        self.ctrl_card.pack(fill="x", pady=(16, 0))
        self.ctrl_card.pack_propagate(False)

        self._build_calibrate_panel()
        self._build_verify_panel()
        self._build_dashboard_column(side)
        self._build_preprocess_column(side)
        self._build_fire_column(side)
        self._build_settings_column(side)
        self._build_team_card(body)
        self._update_bev_hud()

    def _build_team_card(self, parent: tk.Frame) -> None:
        self.team_card = tk.Frame(
            parent, bg=BG_CARD,
            highlightbackground=BORDER, highlightthickness=1,
        )
        hdr = tk.Frame(self.team_card, bg=BG_CARD, height=40)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(
            hdr, text="Thành viên nhóm", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        ).pack(side="left", padx=16)
        tk.Frame(self.team_card, bg=BORDER, height=1).pack(fill="x")

        stage = tk.Frame(self.team_card, bg=BG_DEEP)
        stage.pack(fill="both", expand=True)

        topic_box = tk.Frame(stage, bg=BG_DEEP)
        topic_box.pack(pady=(22, 16))
        tk.Label(
            topic_box, text="ĐỀ TÀI", bg=BG_DEEP, fg=ACCENT,
            font=(FONT_UI, -11, "bold"),
        ).pack(pady=(0, 4))
        tk.Label(
            topic_box,
            text="XÂY DỰNG HỆ THỐNG GIÁM SÁT, NHẬN DIỆN VÀ ĐỊNH VỊ ĐÁM CHÁY ỨNG DỤNG THỊ GIÁC MÁY TÍNH",
            bg=BG_DEEP, fg=TEXT_PRIMARY,
            font=(FONT_UI, -16, "bold"),
            justify="center",
            wraplength=980,
        ).pack()

        self.lbl_team_image = tk.Label(
            stage, bg=BG_DEEP, fg=TEXT_MUTED, font=(FONT_UI, -13), bd=0,
        )
        self.lbl_team_image.pack(expand=True, pady=(0, 20))

    def _render_team_image(self) -> None:
        if self._team_photo is not None:
            return
        if not TEAM_IMAGE_PATH.exists():
            self.lbl_team_image.configure(
                image="", text=f"Không tìm thấy ảnh: {TEAM_IMAGE_PATH.name}"
            )
            return
        with Image.open(TEAM_IMAGE_PATH) as img:
            rgb = img.convert("RGB")
            max_w, max_h = 920, 440
            scale = min(max_w / rgb.width, max_h / rgb.height)
            new_size = (max(1, round(rgb.width * scale)), max(1, round(rgb.height * scale)))
            resample = getattr(Image, "Resampling", Image).LANCZOS
            resized = rgb.resize(new_size, resample)
        self._team_photo = ImageTk.PhotoImage(resized)
        self.lbl_team_image.configure(
            image=self._team_photo, text="", bg="#ffffff",
            highlightbackground=BORDER_STRONG, highlightthickness=1,
        )

    def _build_nav_rail(self) -> None:
        rail = tk.Frame(self.root, bg=BG_DEEP, width=72)
        rail.pack(side="left", fill="y")
        rail.pack_propagate(False)

        # Ô biểu trưng trên cùng (56 px — thẳng hàng thanh tiêu đề)
        brand = tk.Frame(rail, bg=BG_DEEP, height=56)
        brand.pack(fill="x")
        brand.pack_propagate(False)

        mark = tk.Canvas(brand, width=24, height=24, bg=BG_DEEP, highlightthickness=0)
        mark.pack(pady=(9, 1))
        mark.create_rectangle(2, 2, 22, 22, outline=BORDER_STRONG, width=1)
        mark.create_line(12, 5, 12, 19, fill=TEXT_MUTED, width=1)
        mark.create_line(5, 12, 19, 12, fill=TEXT_MUTED, width=1)
        mark.create_oval(9, 9, 15, 15, fill=ACCENT, outline="")
        tk.Label(
            brand, text="PV", bg=BG_DEEP, fg=TEXT_PRIMARY, font=(FONT_MONO, -10, "bold")
        ).pack()

        tk.Frame(rail, bg=BORDER, height=1).pack(fill="x")
        tk.Frame(rail, bg=BG_DEEP, height=8).pack(fill="x")

        self._rail_btns: dict[str, dict] = {}
        for key, title in (
            ("dashboard", "Tổng quan"),
            ("calibrate", "Hiệu chuẩn"),
            ("preprocess", "Tiền xử lý"),
            ("fire", "Tách lửa"),
            ("settings", "Cấu hình"),
            ("team", "Thành viên"),
        ):
            wrap = tk.Frame(rail, bg=BG_DEEP, height=64, cursor="hand2")
            wrap.pack(fill="x", pady=2)
            wrap.pack_propagate(False)

            bar = tk.Frame(wrap, bg=BG_DEEP, width=3)
            bar.pack(side="left", fill="y")

            inner = tk.Frame(wrap, bg=BG_DEEP, cursor="hand2")
            inner.pack(side="left", fill="both", expand=True)

            icon = tk.Canvas(inner, width=22, height=22, bg=BG_DEEP, highlightthickness=0, cursor="hand2")
            icon.pack(pady=(11, 3))
            lbl = tk.Label(inner, text=title, bg=BG_DEEP, fg=TEXT_MUTED, font=(FONT_UI, -10), cursor="hand2")
            lbl.pack()

            for w in (wrap, inner, icon, lbl):
                w.bind("<Button-1>", lambda _e, k=key: self._switch_mode(k))
                w.bind("<Enter>", lambda _e, k=key: self._on_rail_hover(k, True))
                w.bind("<Leave>", lambda _e, k=key: self._on_rail_hover(k, False))

            self._rail_btns[key] = {"wrap": wrap, "bar": bar, "inner": inner, "icon": icon, "lbl": lbl}
            self._draw_rail_icon(icon, key, TEXT_MUTED)

    def _draw_rail_icon(self, canvas: tk.Canvas, key: str, color: str) -> None:
        canvas.delete("all")
        if key == "dashboard":
            for x1, y1, x2, y2 in ((3, 3, 10, 10), (12, 3, 19, 10), (3, 12, 10, 19), (12, 12, 19, 19)):
                canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=1.4)
        elif key == "calibrate":
            canvas.create_rectangle(4, 4, 18, 18, outline=color, width=1)
            for cx, cy in ((4, 4), (18, 4), (18, 18), (4, 18)):
                canvas.create_oval(cx - 2, cy - 2, cx + 2, cy + 2, fill=color, outline="")
        elif key == "verify":
            canvas.create_oval(4, 4, 18, 18, outline=color, width=2)
            canvas.create_line(11, 2, 11, 20, fill=color, width=1)
            canvas.create_line(2, 11, 20, 11, fill=color, width=1)
        elif key == "preprocess":
            for y, x_dot in ((6, 8), (11, 15), (16, 10)):
                canvas.create_line(3, y, 19, y, fill=color, width=1)
                canvas.create_oval(x_dot - 2, y - 2, x_dot + 2, y + 2, fill=color, outline="")
        elif key == "fire":
            canvas.create_polygon(
                11, 3, 16, 10, 17, 15, 13, 19, 9, 19, 5, 15, 6, 10,
                outline=color, fill="", width=1.6, smooth=True,
            )
            canvas.create_oval(9, 12, 13, 16, outline=color, width=1)
        elif key == "team":
            canvas.create_oval(8, 5, 14, 11, outline=color, width=1.5)
            canvas.create_arc(5, 12, 17, 22, start=0, extent=180, style="arc", outline=color, width=1.5)
            canvas.create_oval(3, 8, 7, 12, outline=color, width=1.2)
            canvas.create_arc(1, 13, 9, 21, start=40, extent=140, style="arc", outline=color, width=1.2)
            canvas.create_oval(15, 8, 19, 12, outline=color, width=1.2)
            canvas.create_arc(13, 13, 21, 21, start=0, extent=140, style="arc", outline=color, width=1.2)
        else:
            canvas.create_oval(6, 6, 16, 16, outline=color, width=2)
            for x1, y1, x2, y2 in ((11, 2, 11, 5), (11, 17, 11, 20), (2, 11, 5, 11), (17, 11, 20, 11)):
                canvas.create_line(x1, y1, x2, y2, fill=color, width=2)

    def _on_rail_hover(self, key: str, enter: bool) -> None:
        if key == self.mode:
            return
        bg = BG_CARD if enter else BG_DEEP
        fg = TEXT_SECONDARY if enter else TEXT_MUTED
        info = self._rail_btns[key]
        for w in (info["wrap"], info["inner"], info["icon"], info["lbl"]):
            w.configure(bg=bg)
        info["lbl"].configure(fg=fg)
        self._draw_rail_icon(info["icon"], key, fg)

    def _build_bev_hud_cols(self, parent: tk.Frame) -> tuple[tk.Label, tk.Label]:
        vals: list[tk.Label] = []
        for idx, title in enumerate(("TỌA ĐỘ X", "TỌA ĐỘ Y")):
            if idx > 0:
                tk.Frame(parent, bg=BORDER, width=1).pack(side="left", fill="y", pady=8)
            col = tk.Frame(parent, bg=BG_SUB)
            col.pack(side="left", fill="both", expand=True)
            tk.Label(
                col, text=title, bg=BG_SUB, fg=TEXT_MUTED,
                font=(FONT_UI, -9, "bold"), anchor="center",
            ).pack(pady=(7, 1))
            lbl = tk.Label(
                col, text="—", bg=BG_SUB, fg=TEXT_MUTED,
                font=(FONT_MONO, -13, "bold"), anchor="center",
            )
            lbl.pack()
            vals.append(lbl)
        return vals[0], vals[1]

    def _build_calibrate_panel(self) -> None:
        self.panel_cal = tk.Frame(self.ctrl_card, bg=BG_CARD)

        prompt_row = tk.Frame(self.panel_cal, bg=BG_CARD)
        prompt_row.pack(fill="x", padx=16, pady=(14, 10))
        self.cal_prompt_dot = tk.Canvas(prompt_row, width=10, height=10, bg=BG_CARD, highlightthickness=0)
        self.cal_prompt_dot.pack(side="left", padx=(0, 8), pady=4)
        self._cal_dot_oval = self.cal_prompt_dot.create_oval(2, 2, 8, 8, fill=ACCENT, outline="")
        self.lbl_cal_prompt = tk.Label(
            prompt_row, text="", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -12, "bold"), anchor="w",
        )
        self.lbl_cal_prompt.pack(side="left", fill="x", expand=True)

        rows_wrap = tk.Frame(self.panel_cal, bg=BG_CARD)
        rows_wrap.pack(fill="x", padx=16)
        self._cal_rows: list[tuple[tk.Frame, tk.Canvas, int, tk.Label, tk.Label, tk.Label]] = []
        for i, (wx, wy) in enumerate(self.world_pts):
            row = tk.Frame(rows_wrap, bg=BG_CARD, height=26)
            row.pack(fill="x", pady=1)
            row.pack_propagate(False)

            dot = tk.Canvas(row, width=12, height=26, bg=BG_CARD, highlightthickness=0)
            dot.pack(side="left", padx=(4, 8))
            oval = dot.create_oval(3, 10, 9, 16, fill=BORDER_STRONG, outline="")

            lbl_name = tk.Label(row, text=f"P{i + 1}", bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_MONO, -12), width=3, anchor="w")
            lbl_name.pack(side="left")

            lbl_world = tk.Label(
                row, text=f"{wx:3.0f}, {wy:3.0f} cm", bg=BG_CARD, fg=TEXT_SECONDARY,
                font=(FONT_MONO, -12), anchor="w",
            )
            lbl_world.pack(side="left", padx=(8, 0))

            lbl_px = tk.Label(
                row, text="Chưa chọn", bg=BG_CARD, fg=TEXT_MUTED,
                font=(FONT_MONO, -11), anchor="e",
            )
            lbl_px.pack(side="right", padx=(0, 4))
            self._cal_rows.append((row, dot, oval, lbl_name, lbl_world, lbl_px))

        btn_row = tk.Frame(self.panel_cal, bg=BG_CARD)
        btn_row.pack(fill="x", side="bottom", padx=16, pady=(8, 14))
        self.btn_save = self._make_button(btn_row, "Lưu cấu hình", self._save_calibration, primary=True, width=164, height=34)
        self.btn_save.pack(side="left")
        self.btn_reset = self._make_button(btn_row, "Chọn lại", self._reset_clicks, primary=False, width=152, height=34)
        self.btn_reset.pack(side="right")

    def _build_verify_panel(self) -> None:
        self.panel_ver = tk.Frame(self.ctrl_card, bg=BG_CARD)

        top_row = tk.Frame(self.panel_ver, bg=BG_CARD)
        top_row.pack(fill="x", padx=16, pady=(14, 10))
        tk.Label(
            top_row, text="Điểm kiểm tra đã ghim", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -12, "bold"),
        ).pack(side="left")
        self.lbl_pin_count = tk.Label(
            top_row, text="0 điểm", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_MONO, -12)
        )
        self.lbl_pin_count.pack(side="right")

        self.pin_list_frame = tk.Frame(self.panel_ver, bg=BG_CARD, height=112)
        self.pin_list_frame.pack(fill="x", padx=16)
        self.pin_list_frame.pack_propagate(False)

        btn_row = tk.Frame(self.panel_ver, bg=BG_CARD)
        btn_row.pack(fill="x", side="bottom", padx=16, pady=(8, 14))
        self.btn_clear_pins = self._make_button(btn_row, "Xóa điểm ghim", self._clear_pins, primary=False, width=156, height=34)
        self.btn_clear_pins.pack(side="left")
        self.btn_recal = self._make_button(
            btn_row, "Hiệu chuẩn lại", lambda: self._set_cal_sub("floor"), primary=False, width=160, height=34
        )
        self.btn_recal.pack(side="right")

    def _build_preprocess_column(self, parent: tk.Widget) -> None:
        self.side_prep = tk.Frame(parent, bg=BG_PAGE, width=360, height=592)
        self.side_prep.pack_propagate(False)

        # Thẻ 1: Tham số làm mượt Gaussian (360 × 324)
        card1 = tk.Frame(
            self.side_prep, bg=BG_CARD, width=360, height=324,
            highlightbackground=BORDER, highlightthickness=1,
        )
        card1.pack(fill="x")
        card1.pack_propagate(False)

        hdr1 = tk.Frame(card1, bg=BG_CARD, height=40)
        hdr1.pack(fill="x")
        hdr1.pack_propagate(False)
        tk.Label(
            hdr1, text="Làm mượt Gaussian", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        ).pack(side="left", padx=16)
        self.lbl_prep_badge = tk.Label(
            hdr1, text=self._blur_summary_text(), bg=BG_CARD, fg=ACCENT_SOFT, font=(FONT_MONO, -11)
        )
        self.lbl_prep_badge.pack(side="right", padx=16)
        tk.Frame(card1, bg=BORDER, height=1).pack(fill="x")

        body1 = tk.Frame(card1, bg=BG_CARD)
        body1.pack(fill="both", expand=True, padx=16, pady=14)

        tk.Label(
            body1, text="Kích thước nhân lọc (Kernel)", bg=BG_CARD, fg=TEXT_SECONDARY,
            font=(FONT_UI, -12), anchor="w",
        ).pack(fill="x", pady=(0, 8))

        grid = tk.Frame(body1, bg=BG_CARD)
        grid.pack(fill="x")
        self._ksize_btns: dict[int, tk.Label] = {}
        for idx, (val, label) in enumerate([(0, "Tắt"), (3, "3×3"), (5, "5×5"), (7, "7×7"), (9, "9×9"), (11, "11×11")]):
            r, c = divmod(idx, 3)
            btn = tk.Label(
                grid, text=label, bg=BG_RAISED, fg=TEXT_SECONDARY,
                font=(FONT_MONO, -12), pady=8, cursor="hand2",
                highlightbackground=BORDER_STRONG, highlightthickness=1,
            )
            btn.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 6, 0), pady=4)
            btn.bind("<Button-1>", lambda _e, v=val: self._set_blur_ksize(v))
            self._ksize_btns[val] = btn
        for c in range(3):
            grid.columnconfigure(c, weight=1)

        sig_row = tk.Frame(body1, bg=BG_CARD, height=34)
        sig_row.pack(fill="x", pady=(14, 0))
        sig_row.pack_propagate(False)
        tk.Label(
            sig_row, text="Độ lệch chuẩn σ", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12)
        ).pack(side="left")
        sig_box, self.ent_sigma = self._make_entry(sig_row, width=96, height=28)
        sig_box.pack(side="right")
        self.ent_sigma.bind("<KeyRelease>", lambda _e: self._on_sigma_changed())
        self.ent_sigma.bind("<Return>", lambda _e: self._save_preprocess())

        tk.Label(
            body1,
            text="Đặt σ = 0 để OpenCV tự tính theo kích thước nhân. Kéo vạch xanh trên khung hình để đối chiếu mức khử nhiễu.",
            bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -11),
            wraplength=324, justify="left", anchor="w",
        ).pack(fill="x", pady=(14, 0))

        # Thẻ 2: Thông số chuẩn hóa & Lưu (360 × 252)
        card2 = tk.Frame(
            self.side_prep, bg=BG_CARD, width=360, height=252,
            highlightbackground=BORDER, highlightthickness=1,
        )
        card2.pack(fill="x", pady=(16, 0))
        card2.pack_propagate(False)

        hdr2 = tk.Frame(card2, bg=BG_CARD, height=40)
        hdr2.pack(fill="x")
        hdr2.pack_propagate(False)
        tk.Label(
            hdr2, text="Chuẩn hóa & Lưu cấu hình", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        ).pack(side="left", padx=16)
        tk.Frame(card2, bg=BORDER, height=1).pack(fill="x")

        body2 = tk.Frame(card2, bg=BG_CARD)
        body2.pack(fill="both", expand=True, padx=16, pady=12)

        self.lbl_prep_status_val: tk.Label | None = None
        for key_txt, val_txt in (
            ("Kích thước chuẩn", f"{self.frame_w} × {self.frame_h} px"),
            ("Nội suy thu nhỏ", "INTER_AREA"),
            ("Nội suy phóng to", "INTER_LINEAR"),
            ("Bộ lọc hiện tại", self._blur_summary_text()),
        ):
            r = tk.Frame(body2, bg=BG_CARD, height=28)
            r.pack(fill="x", pady=1)
            r.pack_propagate(False)
            tk.Label(r, text=key_txt, bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -12), anchor="w").pack(side="left")
            lbl_v = tk.Label(r, text=val_txt, bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_MONO, -12), anchor="e")
            lbl_v.pack(side="right")
            if key_txt == "Bộ lọc hiện tại":
                self.lbl_prep_status_val = lbl_v

        btn_row = tk.Frame(body2, bg=BG_CARD)
        btn_row.pack(fill="x", side="bottom", pady=(8, 2))
        self.btn_save_prep = self._make_button(btn_row, "Lưu tham số", self._save_preprocess, primary=True, width=164, height=34)
        self.btn_save_prep.pack(side="left")
        self.btn_revert_prep = self._make_button(btn_row, "Khôi phục", self._revert_preprocess, primary=False, width=152, height=34)
        self.btn_revert_prep.pack(side="right")

    def _make_slider(self, parent: tk.Widget, min_val: int, max_val: int, init_val: int, on_change) -> dict:
        w, h, pad = 326, 22, 9
        cv = tk.Canvas(parent, width=w, height=h, bg=BG_CARD, highlightthickness=0, takefocus=1, cursor="hand2")
        state = {"val": init_val, "focused": False}

        def redraw() -> None:
            cv.delete("all")
            cy = h // 2
            ratio = (state["val"] - min_val) / max(max_val - min_val, 1)
            tx = pad + ratio * (w - 2 * pad)
            cv.create_line(pad, cy, w - pad, cy, fill=BG_RAISED, width=4, capstyle="round")
            if tx > pad:
                cv.create_line(pad, cy, tx, cy, fill=ACCENT, width=4, capstyle="round")
            ring = ACCENT if state["focused"] else BORDER_STRONG
            cv.create_oval(tx - 7, cy - 7, tx + 7, cy + 7, fill=TEXT_PRIMARY, outline=ring, width=2)

        def set_val(val: int, notify: bool = True) -> None:
            clamped = max(min_val, min(max_val, int(val)))
            if clamped == state["val"]:
                return
            state["val"] = clamped
            redraw()
            if notify:
                on_change(clamped)

        def from_event(event) -> None:
            cv.focus_set()
            ratio = (float(event.x) - pad) / max(w - 2 * pad, 1)
            set_val(round(min_val + ratio * (max_val - min_val)))

        cv.bind("<Button-1>", from_event)
        cv.bind("<B1-Motion>", from_event)
        cv.bind("<Left>", lambda e: set_val(state["val"] - (5 if e.state & 0x1 else 1)))
        cv.bind("<Right>", lambda e: set_val(state["val"] + (5 if e.state & 0x1 else 1)))
        cv.bind("<FocusIn>", lambda _e: (state.__setitem__("focused", True), redraw()))
        cv.bind("<FocusOut>", lambda _e: (state.__setitem__("focused", False), redraw()))
        redraw()
        return {"canvas": cv, "set": lambda v: set_val(v, notify=False)}

    def _build_fire_column(self, parent: tk.Widget) -> None:
        self.side_fire = tk.Frame(parent, bg=BG_PAGE, width=360, height=592)
        self.side_fire.pack_propagate(False)

        # Thẻ 1: Ngưỡng màu HSV (360 × 296)
        card1 = tk.Frame(
            self.side_fire, bg=BG_CARD, width=360, height=296,
            highlightbackground=BORDER, highlightthickness=1,
        )
        card1.pack(fill="x")
        card1.pack_propagate(False)

        hdr1 = tk.Frame(card1, bg=BG_CARD, height=40)
        hdr1.pack(fill="x")
        hdr1.pack_propagate(False)
        tk.Label(
            hdr1, text="Ngưỡng màu HSV", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        ).pack(side="left", padx=16)
        self.lbl_hsv_badge = tk.Label(
            hdr1, text=self._hsv_range_text(), bg=BG_CARD, fg=ACCENT_SOFT, font=(FONT_MONO, -11)
        )
        self.lbl_hsv_badge.pack(side="right", padx=16)
        tk.Frame(card1, bg=BORDER, height=1).pack(fill="x")

        body1 = tk.Frame(card1, bg=BG_CARD)
        body1.pack(fill="both", expand=True, padx=16, pady=8)

        self._hsv_sliders: dict[str, dict] = {}
        self._hsv_val_lbls: dict[str, tk.Label] = {}
        for key, label, hi in (
            ("h_min", "Sắc độ H min", 179),
            ("h_max", "Sắc độ H max", 179),
            ("s_min", "Độ bão hòa S min", 255),
            ("v_min", "Độ sáng V min", 255),
        ):
            top = tk.Frame(body1, bg=BG_CARD, height=18)
            top.pack(fill="x", pady=(4, 1))
            top.pack_propagate(False)
            tk.Label(top, text=label, bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12)).pack(side="left")
            val_lbl = tk.Label(top, text=str(self.hsv[key]), bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_MONO, -12))
            val_lbl.pack(side="right")
            sl = self._make_slider(body1, 0, hi, self.hsv[key], lambda v, k=key: self._set_hsv_param(k, v))
            sl["canvas"].pack(fill="x", pady=(0, 2))
            self._hsv_sliders[key] = sl
            self._hsv_val_lbls[key] = val_lbl

        tk.Label(
            body1,
            text="Đặt H min > H max để bắt cả hai đầu dải đỏ (179→0). Phím ←/→ chỉnh ±1 (Shift ±5).",
            bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -11),
            wraplength=324, justify="left", anchor="w",
        ).pack(fill="x", pady=(6, 0))

        # Thẻ 2: Hình thái học, lọc contour & điểm đáy (360 × 280)
        card2 = tk.Frame(
            self.side_fire, bg=BG_CARD, width=360, height=280,
            highlightbackground=BORDER, highlightthickness=1,
        )
        card2.pack(fill="x", pady=(16, 0))
        card2.pack_propagate(False)

        hdr2 = tk.Frame(card2, bg=BG_CARD, height=40)
        hdr2.pack(fill="x")
        hdr2.pack_propagate(False)
        tk.Label(
            hdr2, text="Hình thái học & Điểm đáy", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        ).pack(side="left", padx=16)
        self.lbl_morph_badge = tk.Label(
            hdr2, text=self._morph_summary_text(), bg=BG_CARD, fg=ACCENT_SOFT, font=(FONT_MONO, -11)
        )
        self.lbl_morph_badge.pack(side="right", padx=16)
        tk.Frame(card2, bg=BORDER, height=1).pack(fill="x")

        body2 = tk.Frame(card2, bg=BG_CARD)
        body2.pack(fill="both", expand=True, padx=16, pady=10)

        grid = tk.Frame(body2, bg=BG_CARD)
        grid.pack(fill="x")
        self._morph_btns: dict[int, tk.Label] = {}
        for idx, (val, label) in enumerate([(0, "Tắt"), (3, "3×3"), (5, "5×5"), (7, "7×7"), (9, "9×9"), (11, "11×11")]):
            r, c = divmod(idx, 3)
            btn = tk.Label(
                grid, text=label, bg=BG_RAISED, fg=TEXT_SECONDARY,
                font=(FONT_MONO, -12), pady=4, cursor="hand2",
                highlightbackground=BORDER_STRONG, highlightthickness=1,
            )
            btn.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 6, 0), pady=2)
            btn.bind("<Button-1>", lambda _e, v=val: self._set_morph_ksize(v))
            self._morph_btns[val] = btn
        for c in range(3):
            grid.columnconfigure(c, weight=1)

        tk.Frame(body2, bg=BORDER, height=1).pack(fill="x", pady=(8, 8))

        r_area = tk.Frame(body2, bg=BG_CARD, height=28)
        r_area.pack(fill="x")
        r_area.pack_propagate(False)
        tk.Label(
            r_area, text="Diện tích tối thiểu (px²)", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12)
        ).pack(side="left")
        area_box, self.ent_min_area = self._make_entry(r_area, width=84, height=26)
        area_box.pack(side="right")

        r_trk = tk.Frame(body2, bg=BG_CARD, height=28)
        r_trk.pack(fill="x", pady=(6, 0))
        r_trk.pack_propagate(False)
        tk.Label(r_trk, text="Median N", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12)).pack(side="left")
        med_box, self.ent_med_win = self._make_entry(r_trk, width=60, height=26)
        med_box.pack(side="left", padx=(8, 16))
        tk.Label(r_trk, text="Xác nhận K", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12)).pack(side="left")
        cnf_box, self.ent_confirm = self._make_entry(r_trk, width=60, height=26)
        cnf_box.pack(side="right")

        for ent in (self.ent_min_area, self.ent_med_win, self.ent_confirm):
            ent.bind("<KeyRelease>", lambda _e: self._on_track_param_change())
            ent.bind("<Return>", lambda _e: self._save_fire())

        self.lbl_fire_track_val = tk.Label(
            body2, text="Trạng thái: Chưa phát hiện", bg=BG_CARD, fg=TEXT_MUTED,
            font=(FONT_MONO, -11), anchor="w",
        )
        self.lbl_fire_track_val.pack(fill="x", pady=(8, 0))

        self.lbl_fire_blur_note = tk.Label(
            body2, text="", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -11), anchor="w"
        )
        self.lbl_fire_blur_note.pack(fill="x", pady=(2, 0))

        btn_row = tk.Frame(body2, bg=BG_CARD)
        btn_row.pack(fill="x", side="bottom", pady=(6, 0))
        self.btn_save_fire = self._make_button(btn_row, "Lưu tham số", self._save_fire, primary=True, width=164, height=34)
        self.btn_save_fire.pack(side="left")
        self.btn_revert_fire = self._make_button(btn_row, "Khôi phục", self._revert_fire, primary=False, width=152, height=34)
        self.btn_revert_fire.pack(side="right")
        self._load_fire_inputs()

    def _build_dashboard_column(self, parent: tk.Widget) -> None:
        self.side_dash = tk.Frame(parent, bg=BG_PAGE, width=360, height=592)
        self.side_dash.pack_propagate(False)

        # Thẻ 1: Giám sát mục tiêu 2x2 KPI (360 × 176)
        c1 = tk.Frame(
            self.side_dash, bg=BG_CARD, width=360, height=176,
            highlightbackground=BORDER, highlightthickness=1,
        )
        c1.pack(fill="x")
        c1.pack_propagate(False)
        h1 = tk.Frame(c1, bg=BG_CARD, height=40)
        h1.pack(fill="x")
        h1.pack_propagate(False)
        tk.Label(h1, text="Giám sát mục tiêu", bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_UI, -13, "bold")).pack(side="left", padx=16)
        self.lbl_dash_state = tk.Label(h1, text="AN TOÀN", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_MONO, -11, "bold"))
        self.lbl_dash_state.pack(side="right", padx=16)
        tk.Frame(c1, bg=BORDER, height=1).pack(fill="x")

        g1 = tk.Frame(c1, bg=BG_CARD)
        g1.pack(fill="both", expand=True, padx=14, pady=10)
        self._dash_kpis: dict[str, tk.Label] = {}
        kpi_defs = (
            ("xy", "TỌA ĐỘ SÀN (CM)", 0, 0),
            ("dist", "KHOẢNG CÁCH (DS / 3D)", 0, 1),
            ("pan", "GÓC PAN", 1, 0),
            ("tilt", "GÓC TILT", 1, 1),
        )
        for key, label, r, c in kpi_defs:
            tile = tk.Frame(g1, bg=BG_SUB, height=52, highlightbackground=BORDER, highlightthickness=1)
            tile.grid(row=r, column=c, sticky="nsew", padx=(0 if c == 0 else 4, 4 if c == 0 else 0), pady=(0 if r == 0 else 4, 4 if r == 0 else 0))
            tile.pack_propagate(False)
            tk.Label(tile, text=label, bg=BG_SUB, fg=TEXT_MUTED, font=(FONT_UI, -9, "bold"), anchor="w").pack(fill="x", padx=10, pady=(7, 1))
            val = tk.Label(tile, text="—", bg=BG_SUB, fg=TEXT_PRIMARY, font=(FONT_MONO, -13, "bold"), anchor="w")
            val.pack(fill="x", padx=10)
            self._dash_kpis[key] = val
        g1.columnconfigure(0, weight=1)
        g1.columnconfigure(1, weight=1)
        g1.rowconfigure(0, weight=1)
        g1.rowconfigure(1, weight=1)

        # Thẻ 2: Chế độ & Điều khiển bơm / E-Stop (360 × 176)
        c2 = tk.Frame(
            self.side_dash, bg=BG_CARD, width=360, height=176,
            highlightbackground=BORDER, highlightthickness=1,
        )
        c2.pack(fill="x", pady=(16, 0))
        c2.pack_propagate(False)
        h2 = tk.Frame(c2, bg=BG_CARD, height=40)
        h2.pack(fill="x")
        h2.pack_propagate(False)
        tk.Label(h2, text="Điều khiển chấp hành", bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_UI, -13, "bold")).pack(side="left", padx=16)
        self.lbl_dash_mode_badge = tk.Label(h2, text="TỰ ĐỘNG", bg=BG_CARD, fg=POSITIVE, font=(FONT_MONO, -11, "bold"))
        self.lbl_dash_mode_badge.pack(side="right", padx=16)
        tk.Frame(c2, bg=BORDER, height=1).pack(fill="x")

        b2 = tk.Frame(c2, bg=BG_CARD)
        b2.pack(fill="both", expand=True, padx=16, pady=10)

        mode_row = tk.Frame(b2, bg=BG_CARD)
        mode_row.pack(fill="x")
        self.btn_mode_auto = self._make_button(mode_row, "Tự động", lambda: self._set_ctrl_mode("auto"), primary=True, width=159, height=30)
        self.btn_mode_auto.pack(side="left")
        self.btn_mode_manual = self._make_button(mode_row, "Thủ công", lambda: self._set_ctrl_mode("manual"), primary=False, width=159, height=30)
        self.btn_mode_manual.pack(side="right")

        act_row = tk.Frame(b2, bg=BG_CARD)
        act_row.pack(fill="x", pady=(10, 0))
        self.btn_dash_pump = self._make_button(act_row, "BƠM: ĐANG TẮT", self._toggle_manual_pump, primary=False, width=184, height=32)
        self.btn_dash_pump.pack(side="left")
        self.btn_dash_home = self._make_button(act_row, "Về Home", self._go_home_now, primary=False, width=134, height=32)
        self.btn_dash_home.pack(side="right")

        self.btn_dash_estop = tk.Frame(
            b2, bg=BG_SUB, height=32, highlightbackground=NEGATIVE, highlightthickness=1, cursor="hand2"
        )
        self.btn_dash_estop.pack(fill="x", side="bottom")
        self.btn_dash_estop.pack_propagate(False)
        lbl_es = tk.Label(
            self.btn_dash_estop, text="DỪNG KHẨN CẤP  (TẮT BƠM & VỀ HOME)",
            bg=BG_SUB, fg=NEGATIVE, font=(FONT_UI, -11, "bold"), cursor="hand2",
        )
        lbl_es.pack(fill="both", expand=True)
        for w in (self.btn_dash_estop, lbl_es):
            w.bind("<Button-1>", lambda _e: self._emergency_stop())
            w.bind("<Enter>", lambda _e: (self.btn_dash_estop.configure(bg="#2a1617"), lbl_es.configure(bg="#2a1617")))
            w.bind("<Leave>", lambda _e: (self.btn_dash_estop.configure(bg=BG_SUB), lbl_es.configure(bg=BG_SUB)))

        # Thẻ 3: Điều khiển góc Servo thủ công (360 × 208)
        c3 = tk.Frame(
            self.side_dash, bg=BG_CARD, width=360, height=208,
            highlightbackground=BORDER, highlightthickness=1,
        )
        c3.pack(fill="x", pady=(16, 0))
        c3.pack_propagate(False)
        h3 = tk.Frame(c3, bg=BG_CARD, height=40)
        h3.pack(fill="x")
        h3.pack_propagate(False)
        tk.Label(h3, text="Góc Servo thủ công", bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_UI, -13, "bold")).pack(side="left", padx=16)
        self.lbl_dash_servo_badge = tk.Label(h3, text="", bg=BG_CARD, fg=ACCENT_SOFT, font=(FONT_MONO, -11))
        self.lbl_dash_servo_badge.pack(side="right", padx=16)
        tk.Frame(c3, bg=BORDER, height=1).pack(fill="x")

        b3 = tk.Frame(c3, bg=BG_CARD)
        b3.pack(fill="both", expand=True, padx=16, pady=12)

        self._dash_sliders: dict[str, dict] = {}
        self._dash_slider_lbls: dict[str, tk.Label] = {}
        for key, label, hi, init_v in (
            ("pan", "Pan (trái–phải)", 180, self.manual_pan),
            ("tilt", "Tilt (ngẩng–chúi)", 150, self.manual_tilt),
        ):
            top = tk.Frame(b3, bg=BG_CARD, height=18)
            top.pack(fill="x", pady=(4 if key == "tilt" else 0, 2))
            top.pack_propagate(False)
            tk.Label(top, text=label, bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12)).pack(side="left")
            vl = tk.Label(top, text=f"{init_v}°", bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_MONO, -12))
            vl.pack(side="right")
            sl = self._make_slider(b3, 0, hi, init_v, lambda v, k=key: self._on_manual_angle(k, v))
            sl["canvas"].pack(fill="x", pady=(0, 6))
            self._dash_sliders[key] = sl
            self._dash_slider_lbls[key] = vl

        tk.Label(
            b3,
            text="Kéo thanh trượt để xoay trực tiếp (tự chuyển sang Thủ công). Phím ←/→ chỉnh ±1°, Shift ±5°.",
            bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -11),
            wraplength=324, justify="left", anchor="w",
        ).pack(fill="x", pady=(6, 0))
        self._refresh_dashboard_controls()

    def _update_bev_span_label(self) -> None:
        wpts = np.array(self.world_pts, dtype=np.float64)
        span_x = float(wpts[:, 0].max() - wpts[:, 0].min())
        span_y = float(wpts[:, 1].max() - wpts[:, 1].min())
        self.lbl_bev_span.configure(text=f"{_fmt_input(span_x)} × {_fmt_input(span_y)} cm")

    def _make_entry(self, parent: tk.Widget, width: int = 72, height: int = 28) -> tuple[tk.Frame, tk.Entry]:
        wrap = tk.Frame(
            parent, bg=BG_PAGE, width=width, height=height,
            highlightbackground=BORDER_STRONG, highlightthickness=1,
        )
        wrap.pack_propagate(False)
        ent = tk.Entry(
            wrap, bg=BG_PAGE, fg=TEXT_PRIMARY, insertbackground=TEXT_PRIMARY,
            selectbackground=BG_HOVER, selectforeground=TEXT_PRIMARY,
            relief="flat", bd=0, justify="right", font=(FONT_MONO, -12),
        )
        ent.pack(fill="both", expand=True, padx=8, pady=4)
        ent.bind("<FocusIn>", lambda _e: wrap.configure(highlightbackground=ACCENT))
        ent.bind("<FocusOut>", lambda _e: wrap.configure(highlightbackground=BORDER_STRONG))
        return wrap, ent

    def _make_readonly_field(self, parent: tk.Widget, width: int = 72, height: int = 28) -> tuple[tk.Frame, tk.Label]:
        wrap = tk.Frame(
            parent, bg=BG_SUB, width=width, height=height,
            highlightbackground=BORDER, highlightthickness=1,
        )
        wrap.pack_propagate(False)
        lbl = tk.Label(
            wrap, text="—", bg=BG_SUB, fg=TEXT_MUTED,
            anchor="e", font=(FONT_MONO, -12),
        )
        lbl.pack(fill="both", expand=True, padx=8, pady=4)
        return wrap, lbl

    def _build_settings_column(self, parent: tk.Widget) -> None:
        self.side_settings = tk.Frame(parent, bg=BG_PAGE, width=360, height=592)
        self.side_settings.pack_propagate(False)

        # Thẻ 1: Vùng sàn hiệu chuẩn (360 × 320)
        card_floor = tk.Frame(
            self.side_settings, bg=BG_CARD, width=360, height=320,
            highlightbackground=BORDER, highlightthickness=1,
        )
        card_floor.pack(fill="x")
        card_floor.pack_propagate(False)

        hdr1 = tk.Frame(card_floor, bg=BG_CARD, height=40)
        hdr1.pack(fill="x")
        hdr1.pack_propagate(False)
        tk.Label(
            hdr1, text="Vùng sàn hiệu chuẩn", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        ).pack(side="left", padx=16)
        tk.Label(
            hdr1, text="Đơn vị: cm", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_MONO, -11)
        ).pack(side="right", padx=16)
        tk.Frame(card_floor, bg=BORDER, height=1).pack(fill="x")

        body1 = tk.Frame(card_floor, bg=BG_CARD)
        body1.pack(fill="both", expand=True, padx=16, pady=12)

        row_sz = tk.Frame(body1, bg=BG_CARD, height=30)
        row_sz.pack(fill="x")
        row_sz.pack_propagate(False)
        tk.Label(row_sz, text="Rộng X", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12), width=7, anchor="w").pack(side="left")
        w_box, self.ent_width = self._make_entry(row_sz, width=84)
        w_box.pack(side="left", padx=(4, 16))
        tk.Label(row_sz, text="Sâu Y", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12), width=6, anchor="w").pack(side="left")
        d_box, self.ent_depth = self._make_entry(row_sz, width=84)
        d_box.pack(side="right")

        row_og = tk.Frame(body1, bg=BG_CARD, height=30)
        row_og.pack(fill="x", pady=(8, 0))
        row_og.pack_propagate(False)
        tk.Label(row_og, text="Gốc X₀", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12), width=7, anchor="w").pack(side="left")
        x0_box, self.ent_x0 = self._make_entry(row_og, width=84)
        x0_box.pack(side="left", padx=(4, 16))
        tk.Label(row_og, text="Gốc Y₀", bg=BG_CARD, fg=TEXT_SECONDARY, font=(FONT_UI, -12), width=6, anchor="w").pack(side="left")
        y0_box, self.ent_y0 = self._make_entry(row_og, width=84)
        y0_box.pack(side="right")

        for ent in (self.ent_width, self.ent_depth, self.ent_x0, self.ent_y0):
            ent.bind("<KeyRelease>", lambda _e: self._sync_rect_to_pts())
            ent.bind("<Return>", lambda _e: self._apply_settings())

        tk.Frame(body1, bg=BORDER, height=1).pack(fill="x", pady=(12, 10))

        pt_hdr = tk.Frame(body1, bg=BG_CARD, height=18)
        pt_hdr.pack(fill="x", pady=(0, 4))
        pt_hdr.pack_propagate(False)
        tk.Label(pt_hdr, text="Điểm mốc", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -11), anchor="w").pack(side="left")
        for text, pad_r in (("Y (cm)", 0), ("X (cm)", 12)):
            cell = tk.Frame(pt_hdr, bg=BG_CARD, width=96, height=18)
            cell.pack(side="right", padx=(0, pad_r))
            cell.pack_propagate(False)
            tk.Label(cell, text=text, bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_MONO, -11), anchor="e").pack(fill="both", expand=True, padx=(0, 8))

        self.ent_world_pts: list[tuple[tk.Entry, tk.Entry]] = []
        for i in range(self.n_pts):
            prow = tk.Frame(body1, bg=BG_CARD, height=30)
            prow.pack(fill="x", pady=2)
            prow.pack_propagate(False)

            dot = tk.Canvas(prow, width=10, height=30, bg=BG_CARD, highlightthickness=0)
            dot.pack(side="left", padx=(0, 6))
            dot.create_oval(2, 12, 8, 18, fill=ACCENT, outline="")
            tk.Label(prow, text=f"P{i + 1}", bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_MONO, -12), anchor="w").pack(side="left")

            ey_box, ey = self._make_entry(prow, width=96, height=26)
            ey_box.pack(side="right")
            ex_box, ex = self._make_entry(prow, width=96, height=26)
            ex_box.pack(side="right", padx=(0, 12))
            ex.bind("<Return>", lambda _e: self._apply_settings())
            ey.bind("<Return>", lambda _e: self._apply_settings())
            self.ent_world_pts.append((ex, ey))

        # Thẻ 2: Vị trí thiết bị Pan-Tilt (nhập trực tiếp) -> suy ra X, Y của Camera (360 × 256)
        card_dev = tk.Frame(
            self.side_settings, bg=BG_CARD, width=360, height=256,
            highlightbackground=BORDER, highlightthickness=1,
        )
        card_dev.pack(fill="x", pady=(16, 0))
        card_dev.pack_propagate(False)

        hdr2 = tk.Frame(card_dev, bg=BG_CARD, height=40)
        hdr2.pack(fill="x")
        hdr2.pack_propagate(False)
        tk.Label(
            hdr2, text="Vị trí thiết bị", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        ).pack(side="left", padx=16)
        tk.Label(
            hdr2, text="X · Y · Z (cm)", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_MONO, -11)
        ).pack(side="right", padx=16)
        tk.Frame(card_dev, bg=BORDER, height=1).pack(fill="x")

        body2 = tk.Frame(card_dev, bg=BG_CARD)
        body2.pack(fill="both", expand=True, padx=16, pady=12)

        dev_hdr = tk.Frame(body2, bg=BG_CARD, height=18)
        dev_hdr.pack(fill="x", pady=(0, 4))
        dev_hdr.pack_propagate(False)
        for text, pad_l in (("Cao Z", 8), ("Sâu Y", 8), ("Ngang X", 0)):
            cell = tk.Frame(dev_hdr, bg=BG_CARD, width=72, height=18)
            cell.pack(side="right", padx=(pad_l, 0))
            cell.pack_propagate(False)
            tk.Label(
                cell, text=text, bg=BG_CARD, fg=TEXT_MUTED,
                font=(FONT_MONO, -11), anchor="e",
            ).pack(fill="both", expand=True, padx=(0, 8))

        # Hàng Pan-Tilt: chỉ nhập X, Y; Cao Z khóa cứng theo hằng số ban đầu
        pt_row = tk.Frame(body2, bg=BG_CARD, height=32)
        pt_row.pack(fill="x", pady=4)
        pt_row.pack_propagate(False)
        tk.Label(
            pt_row, text="Pan-Tilt", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -12), anchor="w",
        ).pack(side="left")
        pt_z_box, self.lbl_pt_z = self._make_readonly_field(pt_row, width=72, height=28)
        pt_z_box.pack(side="right", padx=(8, 0))
        self.lbl_pt_z.configure(text=_fmt_input(PANTILT_Z_CM))
        pt_y_box, self.ent_pt_y = self._make_entry(pt_row, width=72, height=28)
        pt_y_box.pack(side="right", padx=(8, 0))
        pt_x_box, self.ent_pt_x = self._make_entry(pt_row, width=72, height=28)
        pt_x_box.pack(side="right")

        # Hàng Camera: suy ra hoàn toàn từ Pan-Tilt (X = X_pt, Y = Y_pt - 5, Z cố định)
        cam_row = tk.Frame(body2, bg=BG_CARD, height=32)
        cam_row.pack(fill="x", pady=4)
        cam_row.pack_propagate(False)
        tk.Label(
            cam_row, text="Camera", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -12), anchor="w",
        ).pack(side="left")
        cam_z_box, self.lbl_cam_z = self._make_readonly_field(cam_row, width=72, height=28)
        cam_z_box.pack(side="right", padx=(8, 0))
        self.lbl_cam_z.configure(text=_fmt_input(CAMERA_Z_CM))
        cam_y_box, self.lbl_cam_y = self._make_readonly_field(cam_row, width=72, height=28)
        cam_y_box.pack(side="right", padx=(8, 0))
        cam_x_box, self.lbl_cam_x = self._make_readonly_field(cam_row, width=72, height=28)
        cam_x_box.pack(side="right")

        for ent in (self.ent_pt_x, self.ent_pt_y):
            ent.bind("<KeyRelease>", lambda _e: self._sync_camera_from_pantilt())
            ent.bind("<Return>", lambda _e: self._apply_settings())

        tk.Label(
            body2,
            text=(
                f"Camera tự suy ra: X = Xₚ, Y = Yₚ − {_fmt_input(abs(CAMERA_Y_OFFSET_CM))} · "
                f"Z cố định ({_fmt_input(PANTILT_Z_CM)} / {_fmt_input(CAMERA_Z_CM)} cm)"
            ),
            bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -11),
            wraplength=324, justify="left", anchor="w",
        ).pack(fill="x", pady=(10, 0))

        btn_row = tk.Frame(body2, bg=BG_CARD)
        btn_row.pack(fill="x", side="bottom", pady=(8, 2))
        self.btn_apply_set = self._make_button(btn_row, "Áp dụng & lưu", self._apply_settings, primary=True, width=164, height=34)
        self.btn_apply_set.pack(side="left")
        self.btn_revert_set = self._make_button(btn_row, "Khôi phục", self._load_settings_inputs, primary=False, width=152, height=34)
        self.btn_revert_set.pack(side="right")

        self._load_settings_inputs()

    def _set_entry_val(self, ent: tk.Entry, val: float) -> None:
        ent.delete(0, "end")
        ent.insert(0, _fmt_input(val))

    def _sync_camera_from_pantilt(self) -> None:
        for src, dst, offset in (
            (self.ent_pt_x, self.lbl_cam_x, 0.0),
            (self.ent_pt_y, self.lbl_cam_y, CAMERA_Y_OFFSET_CM),
        ):
            raw = src.get().strip().replace(",", ".")
            try:
                val = float(raw)
                txt = _fmt_input(val + offset) if math.isfinite(val) else "—"
            except ValueError:
                txt = "—"
            dst.configure(text=txt)

    def _load_settings_inputs(self) -> None:
        wpts = np.array(self.world_pts, dtype=np.float64)
        x0, y0 = float(wpts[:, 0].min()), float(wpts[:, 1].min())
        span_x = float(wpts[:, 0].max() - x0)
        span_y = float(wpts[:, 1].max() - y0)
        self._set_entry_val(self.ent_width, span_x)
        self._set_entry_val(self.ent_depth, span_y)
        self._set_entry_val(self.ent_x0, x0)
        self._set_entry_val(self.ent_y0, y0)
        for (ex, ey), (wx, wy) in zip(self.ent_world_pts, self.world_pts):
            self._set_entry_val(ex, wx)
            self._set_entry_val(ey, wy)
        pt_x, pt_y = get_pantilt_xy_cm(self.cfg)
        self._set_entry_val(self.ent_pt_x, pt_x)
        self._set_entry_val(self.ent_pt_y, pt_y)
        self.lbl_pt_z.configure(text=_fmt_input(PANTILT_Z_CM))
        self.lbl_cam_z.configure(text=_fmt_input(CAMERA_Z_CM))
        self._sync_camera_from_pantilt()

    def _sync_rect_to_pts(self) -> None:
        try:
            w = float(self.ent_width.get().strip().replace(",", "."))
            d = float(self.ent_depth.get().strip().replace(",", "."))
            x0 = float(self.ent_x0.get().strip().replace(",", "."))
            y0 = float(self.ent_y0.get().strip().replace(",", "."))
            pts = build_rect_world_pts(w, d, x0, y0)
        except ValueError:
            return
        for (ex, ey), (wx, wy) in zip(self.ent_world_pts, pts):
            self._set_entry_val(ex, wx)
            self._set_entry_val(ey, wy)

    def _parse_float(self, ent: tk.Entry, name: str) -> float:
        raw = ent.get().strip().replace(",", ".")
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValueError(f"Giá trị '{name}' không hợp lệ.") from exc
        if not math.isfinite(val):
            raise ValueError(f"Giá trị '{name}' phải là số hữu hạn.")
        return val

    def _apply_settings(self) -> None:
        try:
            new_world = [
                [self._parse_float(ex, f"P{i + 1} X"), self._parse_float(ey, f"P{i + 1} Y")]
                for i, (ex, ey) in enumerate(self.ent_world_pts)
            ]
            if _polygon_area(new_world) < 1.0:
                raise ValueError("4 điểm mốc không tạo thành hình chữ nhật/tứ giác hợp lệ.")
            new_pt_xy = (
                self._parse_float(self.ent_pt_x, "Pan-Tilt X"),
                self._parse_float(self.ent_pt_y, "Pan-Tilt Y"),
            )
        except ValueError as exc:
            self._set_status(str(exc), color=NEGATIVE)
            return

        recomputed_H = None
        img_pts = self.cfg.get("img_pts_px") or []
        if len(img_pts) == len(new_world):
            try:
                recomputed_H, _ = compute_homography(img_pts, new_world)
            except ValueError as exc:
                self._set_status(str(exc), color=NEGATIVE)
                return

        self.world_pts = new_world
        self.cfg["world_pts_cm"] = new_world
        set_pantilt_xy_cm(self.cfg, new_pt_xy)
        if recomputed_H is not None:
            self.saved_H = recomputed_H
            self.cfg["homography"] = recomputed_H.tolist()
        if len(self.clicks) == len(new_world):
            try:
                self.preview_H, self.preview_err = compute_homography(self.clicks, new_world)
            except ValueError:
                self.preview_H, self.preview_err = None, None

        self.pins_cm.clear()
        save_config(self.cfg, self.cfg_path)
        self._update_bev_span_label()
        self._load_settings_inputs()
        self._refresh_calibrate_panel()
        self._refresh_verify_panel()
        self._update_bev_hud()

        wpts = np.array(new_world, dtype=np.float64)
        sx = float(wpts[:, 0].max() - wpts[:, 0].min())
        sy = float(wpts[:, 1].max() - wpts[:, 1].min())
        if recomputed_H is not None:
            msg = f"Đã lưu thông số ({_fmt_input(sx)} × {_fmt_input(sy)} cm) và tính lại ma trận Homography"
        else:
            msg = f"Đã lưu thông số ({_fmt_input(sx)} × {_fmt_input(sy)} cm) vào {self.cfg_path.name}"
        print(msg)
        self._set_status(msg, color=POSITIVE)

    def _make_segment_button(self, parent: tk.Widget, text: str, command) -> tk.Label:
        lbl = tk.Label(
            parent, text=text, bg=BG_CARD, fg=TEXT_MUTED,
            font=(FONT_UI, -12), padx=14, pady=5, cursor="hand2",
        )
        lbl.bind("<Button-1>", lambda _e: command())
        return lbl

    def _make_button(
        self, parent: tk.Widget, text: str, command, primary: bool, width: int, height: int
    ) -> tk.Frame:
        bg = TEXT_PRIMARY if primary else BG_RAISED
        fg = BG_DEEP if primary else TEXT_PRIMARY
        border = TEXT_PRIMARY if primary else BORDER_STRONG
        box = tk.Frame(
            parent, bg=bg, width=width, height=height,
            highlightbackground=border, highlightthickness=1, cursor="hand2",
        )
        box.pack_propagate(False)
        lbl = tk.Label(
            box, text=text, bg=bg, fg=fg,
            font=(FONT_UI, -12, "bold" if primary else "normal"), cursor="hand2",
        )
        lbl.pack(fill="both", expand=True)
        box._lbl = lbl  # type: ignore[attr-defined]
        box._primary = primary  # type: ignore[attr-defined]
        box._enabled = True  # type: ignore[attr-defined]
        box._cmd = command  # type: ignore[attr-defined]

        def on_click(_e):
            if box._enabled:
                command()

        def on_enter(_e):
            if not box._enabled:
                return
            hover_bg = "#dcdce0" if box._primary else BG_HOVER
            box.configure(bg=hover_bg)
            lbl.configure(bg=hover_bg)

        def on_leave(_e):
            self._refresh_button_style(box)

        for w in (box, lbl):
            w.bind("<Button-1>", on_click)
            w.bind("<Enter>", on_enter)
            w.bind("<Leave>", on_leave)
        return box

    def _refresh_button_style(self, box: tk.Frame) -> None:
        lbl = box._lbl  # type: ignore[attr-defined]
        if not box._enabled:  # type: ignore[attr-defined]
            box.configure(bg=BG_RAISED, highlightbackground=BORDER, cursor="arrow")
            lbl.configure(bg=BG_RAISED, fg=TEXT_DISABLED, cursor="arrow")
            return
        if getattr(box, "_active_warn", False):
            box.configure(bg=BG_RAISED, highlightbackground=WARNING, cursor="hand2")
            lbl.configure(bg=BG_RAISED, fg=WARNING, cursor="hand2")
            return
        if box._primary:  # type: ignore[attr-defined]
            box.configure(bg=TEXT_PRIMARY, highlightbackground=TEXT_PRIMARY, cursor="hand2")
            lbl.configure(bg=TEXT_PRIMARY, fg=BG_DEEP, cursor="hand2")
        else:
            box.configure(bg=BG_RAISED, highlightbackground=BORDER_STRONG, cursor="hand2")
            lbl.configure(bg=BG_RAISED, fg=TEXT_PRIMARY, cursor="hand2")

    def _set_button_enabled(self, box: tk.Frame, enabled: bool) -> None:
        box._enabled = enabled  # type: ignore[attr-defined]
        self._refresh_button_style(box)

    def _render_keycaps(self) -> None:
        for child in self.keycap_bar.winfo_children():
            child.destroy()

        if self._is_verify_view():
            items = [
                ("Space", "Tạm dừng"),
                ("F", "Thu nhỏ" if self.bev_expanded else "Phóng to"),
                ("C", "Xóa ghim"),
                ("Q", "Thoát"),
            ]
        elif self.mode == "calibrate":
            items = [
                ("Space", "Tạm dừng"),
                ("F", "Thu nhỏ" if self.bev_expanded else "Phóng to"),
                ("R", "Chọn lại"),
                ("Enter", "Lưu"),
                ("Q", "Thoát"),
            ]
        elif self.mode == "preprocess":
            items = [
                ("Space", "Tạm dừng"),
                ("1-3", "Chế độ"),
                ("Enter", "Lưu"),
                ("Q", "Thoát"),
            ]
        elif self.mode == "fire":
            items = [
                ("Space", "Tạm dừng"),
                ("1-3", "Chế độ"),
                ("Enter", "Lưu"),
                ("Q", "Thoát"),
            ]
        elif self.mode == "dashboard":
            items = [
                ("Space", "Tạm dừng"),
                ("1-3", "Chế độ"),
                ("M", "Tự động/Tay"),
                ("H", "Home"),
                ("Q", "Thoát"),
            ]
        elif self.mode == "team":
            items = [("Q", "Thoát")]
        else:
            items = [("Enter", "Áp dụng"), ("Esc", "Thoát")]

        for i, (key, desc) in enumerate(items):
            if i > 0:
                tk.Frame(self.keycap_bar, bg=BG_DEEP, width=12).pack(side="left")
            cap = tk.Label(
                self.keycap_bar, text=key, bg=BG_CARD, fg=TEXT_PRIMARY,
                font=(FONT_MONO, -11), padx=6, pady=2,
                highlightbackground=BORDER_STRONG, highlightthickness=1,
            )
            cap.pack(side="left", pady=9)
            tk.Label(
                self.keycap_bar, text=desc, bg=BG_DEEP, fg=TEXT_MUTED,
                font=(FONT_UI, -11),
            ).pack(side="left", padx=(6, 0), pady=9)

    # ------------------------------------------------------------------
    # Sự kiện chuột & bàn phím
    # ------------------------------------------------------------------
    def _bind_events(self) -> None:
        self.root.protocol("WM_DELETE_WINDOW", self._close)

        def guard(fn):
            def handler(event):
                if isinstance(event.widget, tk.Entry):
                    return
                fn()
            return handler

        self.root.bind("<space>", guard(self._toggle_pause))
        self.root.bind("<f>", guard(lambda: self._toggle_bev_expand() if self.mode == "calibrate" else None))
        self.root.bind("<F>", guard(lambda: self._toggle_bev_expand() if self.mode == "calibrate" else None))
        self.root.bind("<Key-1>", guard(lambda: self._on_view_key(0)))
        self.root.bind("<Key-2>", guard(lambda: self._on_view_key(1)))
        self.root.bind("<Key-3>", guard(lambda: self._on_view_key(2)))
        self.root.bind("<r>", guard(lambda: self._reset_clicks() if self._is_floor_cal() else None))
        self.root.bind("<R>", guard(lambda: self._reset_clicks() if self._is_floor_cal() else None))
        self.root.bind("<Return>", guard(self._on_enter_key))
        self.root.bind("<c>", guard(lambda: self._clear_pins() if self._is_verify_view() else None))
        self.root.bind("<C>", guard(lambda: self._clear_pins() if self._is_verify_view() else None))
        self.root.bind("<m>", guard(lambda: self._set_ctrl_mode("manual" if self.ctrl_mode == "auto" else "auto") if self.mode == "dashboard" else None))
        self.root.bind("<M>", guard(lambda: self._set_ctrl_mode("manual" if self.ctrl_mode == "auto" else "auto") if self.mode == "dashboard" else None))
        self.root.bind("<h>", guard(lambda: self._go_home_now() if self.mode == "dashboard" else None))
        self.root.bind("<H>", guard(lambda: self._go_home_now() if self.mode == "dashboard" else None))
        self.root.bind("<q>", guard(self._close))
        self.root.bind("<Q>", guard(self._close))
        self.root.bind("<Escape>", lambda _e: self._close())

        for canvas, w, h in (
            (self.cam_canvas, CAM_DISP_W, CAM_DISP_H),
            (self.cam_mini_canvas, CAM_MINI_W, CAM_MINI_H),
        ):
            canvas.bind("<Motion>", lambda e, dw=w, dh=h: self._on_cam_motion(e, dw, dh))
            canvas.bind("<Leave>", self._on_mouse_leave)
            canvas.bind("<Button-1>", lambda e, dw=w, dh=h: self._on_cam_click(e, dw, dh))

        for canvas, w, h, pd in (
            (self.bev_canvas, BEV_W, BEV_H, BEV_PAD),
            (self.bev_large_canvas, BEV_LARGE_W, BEV_LARGE_H, BEV_LARGE_PAD),
        ):
            canvas.bind("<Motion>", lambda e, bw=w, bh=h, p=pd: self._on_bev_motion(e, bw, bh, p))
            canvas.bind("<Leave>", self._on_mouse_leave)
            canvas.bind("<Button-1>", lambda e, bw=w, bh=h, p=pd: self._on_bev_click(e, bw, bh, p))

        self.prep_canvas.bind("<Button-1>", self._on_prep_drag)
        self.prep_canvas.bind("<B1-Motion>", self._on_prep_drag)

    def _is_floor_cal(self) -> bool:
        return self.mode == "calibrate" and self.cal_sub == "floor"

    def _is_verify_view(self) -> bool:
        return self.mode == "calibrate" and self.cal_sub == "verify"

    def _is_prep_view(self) -> bool:
        return self.mode == "preprocess"

    def _on_view_key(self, idx: int) -> None:
        if self._is_prep_view():
            self._set_prep_view(("wipe", "blur", "raw")[idx])
        elif self.mode in ("fire", "dashboard"):
            self._set_fire_view(("overlay", "mask", "hsv")[idx])

    def _on_enter_key(self) -> None:
        if self._is_floor_cal():
            self._save_calibration()
        elif self._is_prep_view():
            self._save_preprocess()
        elif self.mode == "fire":
            self._save_fire()
        elif self.mode == "settings":
            self._apply_settings()

    def _on_prep_drag(self, event) -> None:
        if self.prep_view != "wipe":
            return
        self.wipe_ratio = min(0.95, max(0.05, float(event.x) / CAM_DISP_W))

    def _active_H(self) -> np.ndarray | None:
        if self._is_floor_cal():
            if self.preview_H is not None:
                return self.preview_H
            if len(self.clicks) == 0:
                return self.saved_H
            return None
        return self.saved_H

    def _disp_to_frame(self, dx: float, dy: float, disp_w: int = CAM_DISP_W, disp_h: int = CAM_DISP_H) -> tuple[float, float]:
        return dx * (self.frame_w / disp_w), dy * (self.frame_h / disp_h)

    def _frame_to_disp(self, fx: float, fy: float, disp_w: int = CAM_DISP_W, disp_h: int = CAM_DISP_H) -> tuple[float, float]:
        return fx * (disp_w / self.frame_w), fy * (disp_h / self.frame_h)

    def _on_cam_motion(self, event, disp_w: int = CAM_DISP_W, disp_h: int = CAM_DISP_H) -> None:
        if self._is_prep_view():
            return
        fx, fy = self._disp_to_frame(event.x, event.y, disp_w, disp_h)
        self.hover_cam_px = (fx, fy)
        H = self._active_H()
        self.hover_cm = pixel_to_world(fx, fy, H) if H is not None else None
        self._update_hover_readout()

    def _on_bev_motion(
        self,
        event,
        width_px: int = BEV_W,
        height_px: int = BEV_H,
        pad_px: int | tuple[int, int, int, int] = BEV_PAD,
    ) -> None:
        H = self._active_H()
        if H is None:
            return
        bev = build_bev_transform(self.world_pts, H, width_px, pad_px, height_px=height_px)
        wx, wy = bev["bev_to_world"](event.x, event.y)
        self.hover_cm = (wx, wy)
        H_inv = np.linalg.inv(H)
        px = project_world_to_pixel([[wx, wy]], H_inv)[0]
        self.hover_cam_px = (float(px[0]), float(px[1]))
        self._update_hover_readout()

    def _on_mouse_leave(self, _event) -> None:
        self.hover_cam_px = None
        self.hover_cm = None
        self._update_hover_readout()

    def _on_cam_click(self, event, disp_w: int = CAM_DISP_W, disp_h: int = CAM_DISP_H) -> None:
        self.root.focus_set()
        if self.mode in ("settings", "fire", "dashboard", "team") or self._is_prep_view():
            return
        fx, fy = self._disp_to_frame(event.x, event.y, disp_w, disp_h)
        if self._is_floor_cal():
            if len(self.clicks) < self.n_pts:
                self.clicks.append([round(fx, 1), round(fy, 1)])
                if len(self.clicks) == self.n_pts:
                    try:
                        self.preview_H, self.preview_err = compute_homography(self.clicks, self.world_pts)
                        self._set_status(
                            f"Đã tính thử Homography · Sai số chiếu trung bình: {self.preview_err:.2f} cm"
                        )
                    except ValueError as exc:
                        self.preview_H, self.preview_err = None, None
                        self._set_status(str(exc), color=NEGATIVE)
                self._refresh_calibrate_panel()
        else:
            H = self._active_H()
            if H is None:
                return
            wx, wy = pixel_to_world(fx, fy, H)
            self.pins_cm.append((wx, wy))
            print(f"[Kiểm tra] Điểm M{len(self.pins_cm)}: ảnh ({fx:.0f}, {fy:.0f}) px -> sàn ({wx:.2f}, {wy:.2f}) cm")
            self._refresh_verify_panel()

    def _on_bev_click(
        self,
        event,
        width_px: int = BEV_W,
        height_px: int = BEV_H,
        pad_px: int | tuple[int, int, int, int] = BEV_PAD,
    ) -> None:
        self.root.focus_set()
        if not self._is_verify_view():
            return
        H = self._active_H()
        if H is None:
            return
        bev = build_bev_transform(self.world_pts, H, width_px, pad_px, height_px=height_px)
        wx, wy = bev["bev_to_world"](event.x, event.y)
        self.pins_cm.append((wx, wy))
        print(f"[Kiểm tra] Điểm M{len(self.pins_cm)}: bản đồ -> sàn ({wx:.2f}, {wy:.2f}) cm")
        self._refresh_verify_panel()

    # ------------------------------------------------------------------
    # Hành động điều khiển
    # ------------------------------------------------------------------
    def _set_cal_sub(self, sub: str) -> None:
        if sub == "verify" and self.saved_H is None:
            self._set_status("Chưa có ma trận Homography — hãy chọn đủ 4 điểm mốc và lưu trước", color=WARNING)
            return
        self.cal_sub = sub
        self._switch_mode("calibrate")

    def _refresh_cal_seg(self) -> None:
        for key, btn in self.cal_seg_btns:
            active = key == self.cal_sub
            btn.configure(
                bg=BG_RAISED if active else BG_CARD,
                fg=TEXT_PRIMARY if active else TEXT_MUTED,
                font=(FONT_UI, -12, "bold" if active else "normal"),
                highlightbackground=BORDER_STRONG if active else BG_CARD,
                highlightthickness=1,
            )

    def _switch_mode(self, mode: str) -> None:
        if mode == "verify":
            if self.saved_H is None:
                self._set_status("Chưa có ma trận Homography — hãy chọn đủ 4 điểm mốc và lưu trước", color=WARNING)
                return
            self.cal_sub = "verify"
            mode = "calibrate"
        self.mode = mode

        # Cập nhật thanh điều hướng bên trái
        for key, info in self._rail_btns.items():
            active = key == mode
            bg = BG_RAIL_ACTIVE if active else BG_DEEP
            fg = ACCENT if active else TEXT_MUTED
            info["bar"].configure(bg=ACCENT if active else BG_DEEP)
            info["wrap"].configure(bg=bg)
            info["inner"].configure(bg=bg)
            info["icon"].configure(bg=bg)
            info["lbl"].configure(bg=bg, fg=fg, font=(FONT_UI, -10, "bold" if active else "normal"))
            self._draw_rail_icon(info["icon"], key, fg)

        section_titles = {
            "dashboard": "Tổng quan vận hành",
            "calibrate": "Hiệu chuẩn & Kiểm tra sàn",
            "preprocess": "Kiểm tra tiền xử lý ảnh",
            "fire": "Phân vùng lửa (HSV & Hình thái học)",
            "settings": "Thông số thiết bị & mặt sàn",
            "team": "Thành viên nhóm",
        }
        self.lbl_header_section.configure(text=section_titles[mode])

        self.cal_seg_outer.place_forget()
        self.prep_seg_outer.place_forget()
        self.fire_seg_outer.place_forget()

        if mode == "team":
            self.cam_card.pack_forget()
            self.side_col.pack_forget()
            self.team_card.pack(fill="both", expand=True)
            self._render_team_image()
            self._render_keycaps()
            return

        self.team_card.pack_forget()
        if not self.cam_card.winfo_manager():
            self.cam_card.pack(side="left", fill="y")
        if not self.side_col.winfo_manager():
            self.side_col.pack(side="right", fill="y")
        if mode == "calibrate":
            self.cal_seg_outer.place(relx=0.5, rely=0.5, anchor="center")
            self._refresh_cal_seg()
        elif mode == "preprocess":
            self.prep_seg_outer.place(relx=0.5, rely=0.5, anchor="center")
            self._refresh_prep_seg()
        elif mode in ("fire", "dashboard"):
            self.fire_seg_outer.place(relx=0.5, rely=0.5, anchor="center")
            self._refresh_fire_seg()

        self.side_main.pack_forget()
        self.side_dash.pack_forget()
        self.side_prep.pack_forget()
        self.side_fire.pack_forget()
        self.side_settings.pack_forget()

        if mode == "dashboard":
            self.bev_expanded = False
            self._sync_stage_views()
            self._refresh_dashboard_controls()
            self.side_dash.pack(fill="both", expand=True)
        elif mode == "settings":
            self.bev_expanded = False
            self._sync_stage_views()
            self._load_settings_inputs()
            self.side_settings.pack(fill="both", expand=True)
        elif mode == "preprocess":
            self.bev_expanded = False
            self._sync_stage_views()
            self._refresh_preprocess_panel()
            self.side_prep.pack(fill="both", expand=True)
        elif mode == "fire":
            self.bev_expanded = False
            self._sync_stage_views()
            self._refresh_fire_panel()
            self.side_fire.pack(fill="both", expand=True)
        else:
            self.side_main.pack(fill="both", expand=True)
            self.panel_cal.pack_forget()
            self.panel_ver.pack_forget()
            if self._is_floor_cal():
                self.panel_cal.pack(fill="both", expand=True)
                self._refresh_calibrate_panel()
            else:
                self.panel_ver.pack(fill="both", expand=True)
                self._refresh_verify_panel()
            self._sync_stage_views()
        self._render_keycaps()

    def _set_prep_view(self, view: str) -> None:
        self.prep_view = view
        self._refresh_prep_seg()
        hint_map = {
            "wipe": "Kéo vạch xanh trên ảnh để so sánh trước/sau",
            "blur": "Đang hiển thị toàn khung hình sau làm mượt Gaussian",
            "raw": "Đang hiển thị ảnh gốc đã chuẩn hóa kích thước",
        }
        self.lbl_prep_meta_hint.configure(text=hint_map[view])

    def _refresh_prep_seg(self) -> None:
        for key, btn in self.prep_seg_btns:
            active = key == self.prep_view
            btn.configure(
                bg=BG_RAISED if active else BG_CARD,
                fg=TEXT_PRIMARY if active else TEXT_MUTED,
                font=(FONT_UI, -12, "bold" if active else "normal"),
                highlightbackground=BORDER_STRONG if active else BG_CARD,
                highlightthickness=1,
            )

    def _set_blur_ksize(self, ksize: int) -> None:
        self.blur_ksize = ksize
        self._refresh_preprocess_panel()

    def _on_sigma_changed(self) -> None:
        try:
            val = float(self.ent_sigma.get().strip().replace(",", "."))
            if val >= 0.0:
                self.blur_sigma = val
                self._refresh_preprocess_panel()
        except ValueError:
            pass

    def _save_preprocess(self) -> None:
        try:
            sig = float(self.ent_sigma.get().strip().replace(",", "."))
            if sig < 0.0:
                raise ValueError
        except ValueError:
            self._set_status("Độ lệch chuẩn σ phải là số không âm", color=NEGATIVE)
            return
        self.blur_sigma = sig
        self.cfg["blur_ksize"] = int(self.blur_ksize)
        self.cfg["blur_sigma"] = float(self.blur_sigma)
        save_config(self.cfg, self.cfg_path)
        self._refresh_preprocess_panel()
        self._set_status(f"Đã lưu tham số làm mượt ({self._blur_summary_text()}) vào {self.cfg_path.name}", color=POSITIVE)

    def _revert_preprocess(self) -> None:
        self.blur_ksize = int(self.cfg.get("blur_ksize", 5))
        self.blur_sigma = float(self.cfg.get("blur_sigma", 0.0))
        self._refresh_preprocess_panel()
        self._set_status("Đã khôi phục tham số làm mượt từ config.json")

    def _refresh_preprocess_panel(self) -> None:
        for val, btn in self._ksize_btns.items():
            act = val == self.blur_ksize
            btn.configure(
                bg=BG_RAISED if act else BG_CARD,
                fg=ACCENT_SOFT if act else TEXT_SECONDARY,
                font=(FONT_MONO, -12, "bold" if act else "normal"),
                highlightbackground=ACCENT if act else BORDER_STRONG,
            )
        cur_sig = self.ent_sigma.get().strip()
        target_sig = _fmt_input(self.blur_sigma)
        if cur_sig != target_sig and self.root.focus_get() is not self.ent_sigma:
            self.ent_sigma.delete(0, "end")
            self.ent_sigma.insert(0, target_sig)
        summary = self._blur_summary_text()
        self.lbl_prep_badge.configure(text=summary)
        self.lbl_prep_meta_val.configure(text=f"{summary}  (σ = {_fmt_input(self.blur_sigma)})")
        if self.lbl_prep_status_val is not None:
            self.lbl_prep_status_val.configure(text=summary)

    def _set_fire_view(self, view: str) -> None:
        self.fire_view = view
        self._refresh_fire_seg()

    def _refresh_fire_seg(self) -> None:
        for key, btn in self.fire_seg_btns:
            active = key == self.fire_view
            btn.configure(
                bg=BG_RAISED if active else BG_CARD,
                fg=TEXT_PRIMARY if active else TEXT_MUTED,
                font=(FONT_UI, -12, "bold" if active else "normal"),
                highlightbackground=BORDER_STRONG if active else BG_CARD,
                highlightthickness=1,
            )

    def _set_hsv_param(self, key: str, value: int) -> None:
        self.hsv[key] = int(value)
        self._refresh_fire_panel()

    def _set_morph_ksize(self, ksize: int) -> None:
        self.morph_ksize = int(ksize)
        self._refresh_fire_panel()

    def _load_fire_inputs(self) -> None:
        for ent, val in (
            (self.ent_min_area, self.min_area),
            (self.ent_med_win, self.median_window),
            (self.ent_confirm, self.confirm_frames),
        ):
            ent.delete(0, "end")
            ent.insert(0, str(val))

    def _parse_int(self, ent: tk.Entry, name: str, minimum: int) -> int:
        try:
            val = int(ent.get().strip())
        except ValueError as exc:
            raise ValueError(f"Giá trị '{name}' phải là số nguyên.") from exc
        if val < minimum:
            raise ValueError(f"Giá trị '{name}' phải >= {minimum}.")
        return val

    def _on_track_param_change(self) -> None:
        try:
            area = self._parse_int(self.ent_min_area, "Diện tích tối thiểu", 0)
            win = self._parse_int(self.ent_med_win, "Median N", 1)
            cnf = self._parse_int(self.ent_confirm, "Xác nhận K", 1)
        except ValueError:
            return
        self.min_area = area
        self.median_window = win
        self.confirm_frames = cnf
        self.fire_tracker.configure(win, cnf)
        self._refresh_fire_panel()

    def _save_fire(self) -> None:
        try:
            self.min_area = self._parse_int(self.ent_min_area, "Diện tích tối thiểu", 0)
            self.median_window = self._parse_int(self.ent_med_win, "Median N", 1)
            self.confirm_frames = self._parse_int(self.ent_confirm, "Xác nhận K", 1)
        except ValueError as exc:
            self._set_status(str(exc), color=NEGATIVE)
            return
        self.fire_tracker.configure(self.median_window, self.confirm_frames)
        self.cfg["hsv"] = dict(self.hsv)
        self.cfg["morph_ksize"] = int(self.morph_ksize)
        self.cfg["open_ksize"] = int(self.open_ksize)
        self.cfg["close_ksize"] = int(self.morph_ksize)
        self.cfg["core_v_min"] = int(self.core_v_min)
        self.cfg["min_area"] = int(self.min_area)
        self.cfg["median_window"] = int(self.median_window)
        self.cfg["confirm_frames"] = int(self.confirm_frames)
        save_config(self.cfg, self.cfg_path)
        self._load_fire_inputs()
        self._refresh_fire_panel()
        self._set_status(
            f"Đã lưu tách lửa & lọc ({self._hsv_range_text()}, Morph {self._morph_summary_text()}, ≥{self.min_area}px², N={self.median_window}, K={self.confirm_frames})",
            color=POSITIVE,
        )

    def _revert_fire(self) -> None:
        self.hsv = {k: int(v) for k, v in {**DEFAULT_HSV, **(self.cfg.get("hsv") or {})}.items()}
        self.morph_ksize = int(self.cfg.get("close_ksize", self.cfg.get("morph_ksize", DEFAULT_CLOSE_KSIZE)))
        self.open_ksize = int(self.cfg.get("open_ksize", DEFAULT_OPEN_KSIZE))
        self.core_v_min = int(self.cfg.get("core_v_min", DEFAULT_CORE_V_MIN))
        self.min_area = int(self.cfg.get("min_area", DEFAULT_MIN_AREA))
        self.median_window = int(self.cfg.get("median_window", DEFAULT_MEDIAN_WINDOW))
        self.confirm_frames = int(self.cfg.get("confirm_frames", DEFAULT_CONFIRM_FRAMES))
        self.fire_tracker.configure(self.median_window, self.confirm_frames)
        self.fire_tracker.reset()
        self._load_fire_inputs()
        self._refresh_fire_panel()
        self._set_status("Đã khôi phục tham số tách lửa & điểm đáy từ config.json")

    def _refresh_fire_panel(self) -> None:
        for key, val in self.hsv.items():
            self._hsv_val_lbls[key].configure(text=str(val))
            self._hsv_sliders[key]["set"](val)
        for val, btn in self._morph_btns.items():
            act = val == self.morph_ksize
            btn.configure(
                bg=BG_RAISED if act else BG_CARD,
                fg=ACCENT_SOFT if act else TEXT_SECONDARY,
                font=(FONT_MONO, -12, "bold" if act else "normal"),
                highlightbackground=ACCENT if act else BORDER_STRONG,
            )
        self.lbl_hsv_badge.configure(text=self._hsv_range_text())
        self.lbl_morph_badge.configure(text=f"Morph {self._morph_summary_text()}")
        self.lbl_fire_blur_note.configure(text=f"Đầu vào tiền xử lý: {self._blur_summary_text()}")
        self.lbl_fire_meta_val.configure(
            text=f"{self._hsv_range_text()} · ≥{self.min_area}px² · N={self.median_window} K={self.confirm_frames}"
        )

    def _toggle_bev_expand(self) -> None:
        if self.mode != "calibrate":
            return
        self.bev_expanded = not self.bev_expanded
        self._sync_stage_views()
        self._render_keycaps()

    def _sync_stage_views(self) -> None:
        wpts = np.array(self.world_pts, dtype=np.float64)
        span_x = float(wpts[:, 0].max() - wpts[:, 0].min())
        span_y = float(wpts[:, 1].max() - wpts[:, 1].min())
        span_txt = f"{_fmt_input(span_x)} × {_fmt_input(span_y)} cm"

        self.cam_canvas.pack_forget()
        self.bev_large_canvas.pack_forget()
        self.prep_canvas.pack_forget()
        self.fire_canvas.pack_forget()
        self.bev_canvas.pack_forget()
        self.bev_hud_sep.pack_forget()
        self.bev_hud.pack_forget()
        self.cam_mini_canvas.pack_forget()
        self.btn_collapse_bev.pack_forget()
        self.btn_expand_bev.pack_forget()
        self.lbl_main_meta.pack_forget()
        self.uart_bar.pack_forget()
        self.lbl_bev_span.pack_forget()
        self.cam_meta_norm.pack_forget()
        self.cam_meta_prep.pack_forget()
        self.cam_meta_fire.pack_forget()

        if self._is_prep_view():
            self.lbl_main_title.configure(text=f"{self._source_label()} — Tiền xử lý")
            self.lbl_main_meta.configure(text=f"{self.frame_w} × {self.frame_h} px")
            self.lbl_main_meta.pack(side="right", padx=16)
            self.prep_canvas.pack(pady=9)
            self.cam_meta_prep.pack(fill="both", expand=True)
            return

        if self.mode in ("fire", "dashboard"):
            suffix = "Tổng quan" if self.mode == "dashboard" else "Tách lửa"
            self.lbl_main_title.configure(text=f"{self._source_label()} — {suffix}")
            self.uart_bar.pack(side="right", padx=16, pady=8)
            self._refresh_uart_ui()
            self.fire_canvas.pack(pady=9)
            self.cam_meta_fire.pack(fill="both", expand=True)
            return

        self.cam_meta_norm.pack(fill="both", expand=True)
        if self.bev_expanded and self.mode == "calibrate":
            self.lbl_main_title.configure(text="Bản đồ tọa độ sàn")
            self.lbl_main_meta.configure(text=span_txt)
            self.btn_collapse_bev.pack(side="right", padx=(0, 12), pady=8)
            self.lbl_main_meta.pack(side="right", padx=(0, 12))
            self.bev_large_canvas.pack(pady=0)

            self.lbl_side_title.configure(text=self._source_label())
            self.lbl_bev_span.configure(text=f"{self.frame_w} × {self.frame_h}")
            self.lbl_bev_span.pack(side="right", padx=(0, 16))
            self.cam_mini_canvas.pack(pady=60)
        else:
            self.lbl_main_title.configure(text=self._source_label())
            self.lbl_main_meta.configure(text=f"{self.frame_w} × {self.frame_h} px")
            self.lbl_main_meta.pack(side="right", padx=16)
            self.cam_canvas.pack(pady=9)

            self.lbl_side_title.configure(text="Bản đồ tọa độ sàn")
            self.lbl_bev_span.configure(text=span_txt)
            self.btn_expand_bev.pack(side="right", padx=(0, 12), pady=8)
            self.lbl_bev_span.pack(side="right", padx=(0, 10))
            self.bev_canvas.pack(pady=0)
            self.bev_hud_sep.pack(fill="x")
            self.bev_hud.pack(fill="x")

    def _toggle_pause(self) -> None:
        if not self.reader.is_live:
            return
        self.paused = not self.paused
        self.btn_pause._lbl.configure(text="Tiếp tục" if self.paused else "Tạm dừng")  # type: ignore[attr-defined]
        self.lbl_stream_state.configure(text="Tạm dừng" if self.paused else "Trực tiếp")
        self.status_dot.itemconfig(self._status_oval, fill=WARNING if self.paused else POSITIVE)

    def _reset_clicks(self) -> None:
        self.clicks.clear()
        self.preview_H = None
        self.preview_err = None
        self._refresh_calibrate_panel()
        self._set_status("Đã xóa các điểm vừa chọn — nhấp lại từ P1")

    def _save_calibration(self) -> None:
        if self.preview_H is None or len(self.clicks) != self.n_pts:
            return
        self.cfg["camera_source"] = self.source
        self.cfg["img_pts_px"] = self.clicks
        self.cfg["homography"] = self.preview_H.tolist()
        save_config(self.cfg, self.cfg_path)
        self.saved_H = self.preview_H.copy()
        err = self.preview_err or 0.0
        msg = f"Đã lưu Homography vào {self.cfg_path.name} · Sai số chiếu: {err:.2f} cm"
        print(msg)
        self._set_status(msg, color=POSITIVE)
        self._switch_mode("verify")

    def _clear_pins(self) -> None:
        self.pins_cm.clear()
        self._refresh_verify_panel()

    def _set_status(self, text: str, color: str = TEXT_SECONDARY) -> None:
        self.lbl_footer_status.configure(text=text, fg=color)

    def _active_metric_pt(self) -> tuple[float, float] | None:
        if self.hover_cm is not None:
            return self.hover_cm
        if self._is_verify_view() and self.pins_cm:
            return self.pins_cm[-1]
        return None

    def _update_bev_hud(self) -> None:
        pt = self._active_metric_pt()
        if pt is None:
            for lbl in (self.lbl_bev_x, self.lbl_bev_y):
                lbl.configure(text="—", fg=TEXT_MUTED)
            return
        wx, wy = pt
        self.lbl_bev_x.configure(text=f"{wx:.1f} cm", fg=PROBE)
        self.lbl_bev_y.configure(text=f"{wy:.1f} cm", fg=PROBE)

    def _update_hover_readout(self) -> None:
        if self.hover_cm is not None:
            wx, wy = self.hover_cm
            self.lbl_hover_world.configure(text=f"X {wx:6.1f} cm   Y {wy:6.1f} cm")
        else:
            self.lbl_hover_world.configure(text="X      —      Y      —")
        if self.hover_cam_px is not None:
            fx, fy = self.hover_cam_px
            self.lbl_hover_px.configure(text=f"Điểm ảnh  {fx:4.0f}, {fy:4.0f} px")
        else:
            self.lbl_hover_px.configure(text="Điểm ảnh   —")
        self._update_bev_hud()

    def _refresh_calibrate_panel(self) -> None:
        picked = len(self.clicks)
        if picked < self.n_pts:
            wx, wy = self.world_pts[picked]
            self.lbl_cal_prompt.configure(text=f"Chọn điểm P{picked + 1} tại ({wx:.0f}, {wy:.0f}) cm")
            self.cal_prompt_dot.itemconfig(self._cal_dot_oval, fill=ACCENT)
        else:
            self.lbl_cal_prompt.configure(text="Đã đủ 4 điểm mốc — kiểm tra bản đồ rồi lưu")
            self.cal_prompt_dot.itemconfig(self._cal_dot_oval, fill=POSITIVE)

        for i, (row, dot, oval, lbl_name, lbl_world, lbl_px) in enumerate(self._cal_rows):
            wx, wy = self.world_pts[i]
            is_done = i < picked
            is_next = i == picked
            row_bg = BG_RAISED if is_next else BG_CARD
            row.configure(bg=row_bg)
            dot.configure(bg=row_bg)
            lbl_name.configure(bg=row_bg, fg=TEXT_PRIMARY if (is_done or is_next) else TEXT_MUTED)
            lbl_world.configure(
                bg=row_bg,
                text=f"{_fmt_input(wx):>3s}, {_fmt_input(wy):>3s} cm",
                fg=TEXT_PRIMARY if is_next else TEXT_SECONDARY,
            )
            if is_done:
                u, v = self.clicks[i]
                dot.itemconfig(oval, fill=POSITIVE)
                lbl_px.configure(bg=row_bg, text=f"{u:4.0f}, {v:4.0f} px", fg=TEXT_PRIMARY)
            elif is_next:
                dot.itemconfig(oval, fill=ACCENT)
                lbl_px.configure(bg=row_bg, text="Đang chọn", fg=ACCENT)
            else:
                dot.itemconfig(oval, fill=BORDER_STRONG)
                lbl_px.configure(bg=row_bg, text="Chưa chọn", fg=TEXT_MUTED)

        self._set_button_enabled(self.btn_save, self.preview_H is not None)
        self._set_button_enabled(self.btn_reset, picked > 0)

    def _refresh_verify_panel(self) -> None:
        total = len(self.pins_cm)
        self.lbl_pin_count.configure(text=f"{total} điểm")
        self._set_button_enabled(self.btn_clear_pins, total > 0)
        self._update_bev_hud()

        for child in self.pin_list_frame.winfo_children():
            child.destroy()

        if total == 0:
            tk.Label(
                self.pin_list_frame,
                text="Nhấp vào khung hình camera hoặc bản đồ sàn để ghim tọa độ kiểm tra",
                bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, -12),
                wraplength=320, justify="left", anchor="nw",
            ).pack(fill="both", expand=True, pady=(8, 0))
            return

        start = max(total - 4, 0)
        H = self._active_H()
        H_inv = np.linalg.inv(H) if H is not None else None
        for idx in range(start, total):
            wx, wy = self.pins_cm[idx]
            row = tk.Frame(self.pin_list_frame, bg=BG_CARD, height=26)
            row.pack(fill="x", pady=1)
            row.pack_propagate(False)

            dot = tk.Canvas(row, width=12, height=26, bg=BG_CARD, highlightthickness=0)
            dot.pack(side="left", padx=(2, 6))
            dot.create_oval(3, 10, 9, 16, fill=PROBE, outline="")

            tk.Label(
                row, text=f"M{idx + 1}", bg=BG_CARD, fg=TEXT_PRIMARY,
                font=(FONT_MONO, -12), width=3, anchor="w",
            ).pack(side="left")
            tk.Label(
                row, text=f"{wx:5.1f}, {wy:5.1f} cm", bg=BG_CARD, fg=TEXT_PRIMARY,
                font=(FONT_MONO, -12), anchor="w",
            ).pack(side="left", padx=(4, 0))

            if H_inv is not None:
                p = project_world_to_pixel([[wx, wy]], H_inv)[0]
                px_txt = f"{p[0]:4.0f}, {p[1]:4.0f} px"
            else:
                px_txt = "—"
            tk.Label(
                row, text=px_txt, bg=BG_CARD, fg=TEXT_MUTED,
                font=(FONT_MONO, -11), anchor="e",
            ).pack(side="right")

    # ------------------------------------------------------------------
    # Vẽ khung hình & lớp phủ kỹ thuật tiết chế
    # ------------------------------------------------------------------
    def _draw_blended_grid_cam(self, bgr: np.ndarray, H: np.ndarray, disp_w: int, disp_h: int) -> np.ndarray:
        H_inv = np.linalg.inv(H)
        wpts = np.array(self.world_pts, dtype=np.float64)
        x0, y0 = float(wpts[:, 0].min()), float(wpts[:, 1].min())
        x1, y1 = float(wpts[:, 0].max()), float(wpts[:, 1].max())
        sx, sy = disp_w / self.frame_w, disp_h / self.frame_h
        step_x = _grid_step(max(x1 - x0, 1.0))
        step_y = _grid_step(max(y1 - y0, 1.0))

        overlay = bgr.copy()
        for x in np.arange(x0, x1 + 1e-6, step_x):
            pts = project_world_to_pixel([[x, y0], [x, y1]], H_inv)
            p1 = (int(round(pts[0, 0] * sx)), int(round(pts[0, 1] * sy)))
            p2 = (int(round(pts[1, 0] * sx)), int(round(pts[1, 1] * sy)))
            cv2.line(overlay, p1, p2, BGR_GRID, 1, cv2.LINE_AA)
        for y in np.arange(y0, y1 + 1e-6, step_y):
            pts = project_world_to_pixel([[x0, y], [x1, y]], H_inv)
            p1 = (int(round(pts[0, 0] * sx)), int(round(pts[0, 1] * sy)))
            p2 = (int(round(pts[1, 0] * sx)), int(round(pts[1, 1] * sy)))
            cv2.line(overlay, p1, p2, BGR_GRID, 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.35, bgr, 0.65, 0)

        poly = project_world_to_pixel(self.world_pts, H_inv)
        poly[:, 0] *= sx
        poly[:, 1] *= sy
        thickness = 2 if disp_w >= 600 else 1
        cv2.polylines(out, [np.round(poly).astype(np.int32)], True, BGR_ACCENT, thickness, cv2.LINE_AA)
        return out

    def _draw_blended_bev(
        self,
        raw_bgr: np.ndarray,
        H: np.ndarray,
        width_px: int,
        height_px: int,
        pad_px: int | tuple[int, int, int, int],
    ) -> tuple[np.ndarray, dict]:
        bev_info = build_bev_transform(self.world_pts, H, width_px, pad_px, height_px=height_px)
        warped = cv2.warpPerspective(
            raw_bgr, bev_info["M_bev"], (width_px, height_px), borderValue=(15, 15, 16)
        )
        base = cv2.convertScaleAbs(warped, alpha=0.68, beta=0)
        x0, y0, x1, y1 = bev_info["bounds"]
        w2b = bev_info["world_to_bev"]

        step_x = _grid_step(max(x1 - x0, 1.0))
        step_y = _grid_step(max(y1 - y0, 1.0))
        overlay = base.copy()
        for x in np.arange(x0, x1 + 1e-6, step_x):
            p1, p2 = w2b(x, y0), w2b(x, y1)
            cv2.line(overlay, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), BGR_GRID, 1, cv2.LINE_AA)
        for y in np.arange(y0, y1 + 1e-6, step_y):
            p1, p2 = w2b(x0, y), w2b(x1, y)
            cv2.line(overlay, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), BGR_GRID, 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.44, base, 0.56, 0)

        # Che lề thước đo xung quanh vùng sàn bằng nền tối để chữ số trục rõ nét
        poly = np.array([w2b(x, y) for x, y in self.world_pts], dtype=np.float64)
        mask = np.zeros((height_px, width_px), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
        gutter = np.full_like(out, (16, 15, 15))
        out = np.where(mask[:, :, None] == 255, out, gutter)
        cv2.polylines(out, [np.round(poly).astype(np.int32)], True, BGR_ACCENT, 2, cv2.LINE_AA)
        return out, bev_info

    def _draw_tag(
        self,
        canvas: tk.Canvas,
        x: float,
        y: float,
        text: str,
        border_color: str = BORDER_STRONG,
        fg: str = TEXT_PRIMARY,
        dx: int = 10,
        dy: int = -14,
        anchor: str = "w",
    ) -> None:
        cw, ch = int(canvas["width"]), int(canvas["height"])
        tx, ty = x + dx, y + dy
        tid = canvas.create_text(tx, ty, text=text, fill=fg, font=(FONT_MONO, -11), anchor=anchor)
        x1, y1, x2, y2 = canvas.bbox(tid)
        shift_x = max(6 - x1, 0) + min(cw - 6 - x2, 0)
        shift_y = max(6 - y1, 0) + min(ch - 6 - y2, 0)
        if shift_x or shift_y:
            canvas.move(tid, shift_x, shift_y)
            x1, y1, x2, y2 = canvas.bbox(tid)
        rect = canvas.create_rectangle(x1 - 5, y1 - 2, x2 + 5, y2 + 2, fill=BG_DEEP, outline=border_color, width=1)
        canvas.tag_raise(tid, rect)

    def _draw_reticle(self, canvas: tk.Canvas, x: float, y: float, color: str, radius: int = 6) -> None:
        canvas.create_oval(x - radius, y - radius, x + radius, y + radius, outline=color, width=2)
        canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline="")

    def _draw_ruler_pill(
        self, canvas: tk.Canvas, x: float, y: float, text: str, anchor: str, font_size: int
    ) -> None:
        tid = canvas.create_text(x, y, text=text, fill=PROBE, font=(FONT_MONO, font_size, "bold"), anchor=anchor)
        x1, y1, x2, y2 = canvas.bbox(tid)
        rect = canvas.create_rectangle(x1 - 4, y1 - 1, x2 + 4, y2 + 1, fill=BG_DEEP, outline=PROBE, width=1)
        canvas.tag_raise(tid, rect)

    def _render_camera_canvas(self, canvas: tk.Canvas, disp_w: int, disp_h: int, compact: bool) -> None:
        canvas.delete("all")
        if self.frame_base is None:
            canvas.create_text(
                disp_w // 2, disp_h // 2,
                text="Đang kết nối camera...",
                fill=TEXT_SECONDARY, font=(FONT_UI, -11 if compact else -13),
            )
            return

        disp_bgr = cv2.resize(self.frame_base, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
        H = self._active_H()
        if H is not None and (self._is_verify_view() or self.mode == "settings" or self.preview_H is not None):
            disp_bgr = self._draw_blended_grid_cam(disp_bgr, H, disp_w, disp_h)

        rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
        self._cam_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.create_image(0, 0, image=self._cam_photo, anchor="nw")

        if self._is_floor_cal():
            pts_disp = [self._frame_to_disp(u, v, disp_w, disp_h) for u, v in self.clicks]
            if len(pts_disp) >= 2:
                flat = [c for p in pts_disp for c in p]
                if len(pts_disp) == self.n_pts:
                    flat += list(pts_disp[0])
                canvas.create_line(*flat, fill=ACCENT, width=1 if compact else 2)
            for i, (dx, dy) in enumerate(pts_disp):
                self._draw_reticle(canvas, dx, dy, POSITIVE if self.preview_H is not None else ACCENT, radius=4 if compact else 6)
                if not compact:
                    self._draw_tag(canvas, dx, dy, f"P{i + 1}", border_color=ACCENT)
        elif H is not None:
            H_inv = np.linalg.inv(H)
            wpts = np.array(self.world_pts, dtype=np.float64)
            cx_cm = (wpts[:, 0].min() + wpts[:, 0].max()) / 2.0
            cy_cm = (wpts[:, 1].min() + wpts[:, 1].max()) / 2.0

            corners_px = project_world_to_pixel(self.world_pts, H_inv)
            for i, ((wx, wy), (px, py)) in enumerate(zip(self.world_pts, corners_px)):
                dx, dy = self._frame_to_disp(float(px), float(py), disp_w, disp_h)
                if compact:
                    canvas.create_oval(dx - 3, dy - 3, dx + 3, dy + 3, fill=ACCENT, outline=BG_DEEP, width=1)
                else:
                    self._draw_reticle(canvas, dx, dy, ACCENT, radius=5)
                    is_right = wx >= cx_cm
                    is_top = wy >= cy_cm
                    self._draw_tag(
                        canvas, dx, dy, f"P{i + 1} ({_fmt_input(wx)}, {_fmt_input(wy)})",
                        border_color=ACCENT, fg=ACCENT_SOFT,
                        dx=12 if is_right else -12, dy=-14 if is_top else 16,
                        anchor="w" if is_right else "e",
                    )

            mpx = project_world_to_pixel([[cx_cm, cy_cm]], H_inv)[0]
            mx, my = self._frame_to_disp(float(mpx[0]), float(mpx[1]), disp_w, disp_h)
            arm = 4 if compact else 7
            canvas.create_line(mx - arm, my, mx + arm, my, fill=ACCENT, width=1)
            canvas.create_line(mx, my - arm, mx, my + arm, fill=ACCENT, width=1)

            for i, (wx, wy) in enumerate(self.pins_cm):
                p = project_world_to_pixel([[wx, wy]], H_inv)[0]
                dx, dy = self._frame_to_disp(float(p[0]), float(p[1]), disp_w, disp_h)
                self._draw_reticle(canvas, dx, dy, PROBE, radius=4 if compact else 6)
                if not compact:
                    self._draw_tag(canvas, dx, dy, f"M{i + 1} ({wx:.1f}, {wy:.1f})", border_color=PROBE)

        if self.hover_cam_px is not None:
            hx, hy = self._frame_to_disp(*self.hover_cam_px, disp_w, disp_h)
            if 0 <= hx <= disp_w and 0 <= hy <= disp_h:
                r = 4 if compact else 5
                canvas.create_oval(hx - r - 1, hy - r - 1, hx + r + 1, hy + r + 1, outline=BG_DEEP, width=2)
                canvas.create_oval(hx - r, hy - r, hx + r, hy + r, outline=TEXT_PRIMARY, width=1)

    def _render_bev_canvas(
        self,
        canvas: tk.Canvas,
        width_px: int,
        height_px: int,
        pad_px: int | tuple[int, int, int, int],
        detailed: bool,
    ) -> None:
        canvas.delete("all")
        H = self._active_H()
        if self.frame_base is None or H is None:
            msg = (
                f"Đang chọn điểm mốc ({len(self.clicks)}/{self.n_pts})"
                if self.mode == "calibrate" and len(self.clicks) > 0
                else "Chọn đủ 4 điểm mốc để dựng bản đồ tọa độ sàn"
            )
            canvas.create_rectangle(1, 1, width_px - 2, height_px - 2, outline=BORDER, width=1)
            canvas.create_text(
                width_px // 2, height_px // 2, text=msg,
                fill=TEXT_MUTED, font=(FONT_UI, -13 if detailed else -12),
                width=width_px - 48, justify="center",
            )
            return

        bev_bgr, bev_info = self._draw_blended_bev(self.frame_base, H, width_px, height_px, pad_px)
        bev_rgb = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2RGB)
        self._bev_photo = ImageTk.PhotoImage(Image.fromarray(bev_rgb))
        canvas.create_image(0, 0, image=self._bev_photo, anchor="nw")

        x0, y0, x1, y1 = bev_info["bounds"]
        w2b = bev_info["world_to_bev"]
        bx0, by_bottom = w2b(x0, y0)
        bx1, by_top = w2b(x1, y1)
        step_x = _grid_step(max(x1 - x0, 1.0))
        step_y = _grid_step(max(y1 - y0, 1.0))
        tick_font = (FONT_MONO, -11 if detailed else -10)
        x_lbl_y = by_bottom + (16 if detailed else 13)
        y_lbl_x = bx0 - (10 if detailed else 7)

        for x in np.arange(x0, x1 + 1e-6, step_x):
            bx, by = w2b(x, y0)
            canvas.create_line(bx, by, bx, by + 4, fill=BORDER_STRONG, width=1)
            canvas.create_text(bx, x_lbl_y, text=f"{x:.0f}", fill=TEXT_SECONDARY, font=tick_font)
        for y in np.arange(y0, y1 + 1e-6, step_y):
            bx, by = w2b(x0, y)
            canvas.create_line(bx - 4, by, bx, by, fill=BORDER_STRONG, width=1)
            canvas.create_text(y_lbl_x, by, text=f"{y:.0f}", fill=TEXT_SECONDARY, font=tick_font, anchor="e")

        hdr_y = max(11.0, by_top - 12.0)
        title_font = (FONT_UI, -11 if detailed else -10, "bold")
        canvas.create_text(max(8.0, bx0 - 4.0), hdr_y, text="↑ Y (cm)", fill=TEXT_SECONDARY, font=title_font, anchor="w")
        canvas.create_text(
            (bx0 + bx1) / 2.0, min(height_px - 8.0, by_bottom + (35.0 if detailed else 28.0)),
            text="Trục X (cm) →", fill=TEXT_SECONDARY, font=title_font, anchor="center",
        )
        scale_txt = (
            f"1 ô = {_fmt_input(step_x)} cm"
            if abs(step_x - step_y) < 1e-6
            else f"1 ô = {_fmt_input(step_x)}×{_fmt_input(step_y)} cm"
        )
        sid = canvas.create_text(bx1, hdr_y, text=scale_txt, fill=TEXT_SECONDARY, font=(FONT_MONO, -10), anchor="e")
        sx1, sy1, sx2, sy2 = canvas.bbox(sid)
        sbox = canvas.create_rectangle(sx1 - 5, sy1 - 1, sx2 + 5, sy2 + 1, fill=BG_CARD, outline=BORDER, width=1)
        canvas.tag_raise(sid, sbox)

        mx, my = w2b((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        arm = 8 if detailed else 5
        canvas.create_line(mx - arm, my, mx + arm, my, fill=ACCENT, width=1)
        canvas.create_line(mx, my - arm, mx, my + arm, fill=ACCENT, width=1)

        cx_cm, cy_cm = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        for i, (wx, wy) in enumerate(self.world_pts):
            bx, by = w2b(wx, wy)
            r = 4 if detailed else 3
            canvas.create_oval(bx - r, by - r, bx + r, by + r, fill=ACCENT, outline=BG_DEEP, width=1)
            if i == 0:
                canvas.create_oval(bx - r - 3, by - r - 3, bx + r + 3, by + r + 3, outline=ACCENT_SOFT, width=1)
            is_right = wx >= cx_cm
            is_top = wy >= cy_cm
            if detailed:
                self._draw_tag(
                    canvas, bx, by, f"P{i + 1} ({_fmt_input(wx)}, {_fmt_input(wy)})",
                    border_color=ACCENT, fg=ACCENT_SOFT,
                    dx=-10 if is_right else 10, dy=14 if is_top else -14,
                    anchor="e" if is_right else "w",
                )
            else:
                canvas.create_text(
                    bx + (-6 if is_right else 6), by + (10 if is_top else -10),
                    text=f"P{i + 1}", fill=ACCENT_SOFT, font=(FONT_MONO, -9, "bold"),
                    anchor="e" if is_right else "w",
                )

        # Đường gióng tọa độ X/Y
        target_cm = self._active_metric_pt()
        if target_cm is not None:
            tx, ty = w2b(*target_cm)
            if bx0 - 2 <= tx <= bx1 + 2 and by_top - 2 <= ty <= by_bottom + 2:
                canvas.create_line(tx, ty, tx, by_bottom, fill=PROBE, dash=(3, 3), width=1)
                canvas.create_line(tx, ty, bx0, ty, fill=PROBE, dash=(3, 3), width=1)
            self._draw_ruler_pill(canvas, min(max(tx, bx0), bx1), x_lbl_y, f"{target_cm[0]:.1f}", "center", -10)
            self._draw_ruler_pill(canvas, y_lbl_x, min(max(ty, by_top), by_bottom), f"{target_cm[1]:.1f}", "e", -10)

        if self._is_verify_view():
            for i, (wx, wy) in enumerate(self.pins_cm):
                bx, by = w2b(wx, wy)
                self._draw_reticle(canvas, bx, by, PROBE, radius=6 if detailed else 5)
                lbl = f"M{i + 1} ({wx:.1f}, {wy:.1f})" if detailed else f"M{i + 1}"
                self._draw_tag(canvas, bx, by, lbl, border_color=PROBE)

        if self.hover_cm is not None:
            bx, by = w2b(*self.hover_cm)
            if 0 <= bx <= width_px and 0 <= by <= height_px:
                canvas.create_oval(bx - 6, by - 6, bx + 6, by + 6, outline=BG_DEEP, width=2)
                canvas.create_oval(bx - 5, by - 5, bx + 5, by + 5, outline=PROBE, width=1)
                if detailed:
                    self._draw_tag(
                        canvas, bx, by, f"({self.hover_cm[0]:.1f}, {self.hover_cm[1]:.1f}) cm",
                        border_color=PROBE, fg=TEXT_PRIMARY,
                    )

    def _render_preprocess_canvas(self) -> None:
        canvas = self.prep_canvas
        canvas.delete("all")
        if self.frame_base is None:
            canvas.create_text(
                CAM_DISP_W // 2, CAM_DISP_H // 2,
                text="Đang kết nối camera...", fill=TEXT_SECONDARY, font=(FONT_UI, -13),
            )
            return

        prep_cfg = {**self.cfg, "blur_ksize": self.blur_ksize, "blur_sigma": self.blur_sigma}
        raw_disp = cv2.resize(resize_frame(self.frame_base, prep_cfg), (CAM_DISP_W, CAM_DISP_H), interpolation=cv2.INTER_AREA)
        blur_disp = cv2.resize(preprocess_frame(self.frame_base, prep_cfg), (CAM_DISP_W, CAM_DISP_H), interpolation=cv2.INTER_AREA)

        if self.prep_view == "raw":
            comp = raw_disp
        elif self.prep_view == "blur":
            comp = blur_disp
        else:
            split_x = int(round(self.wipe_ratio * CAM_DISP_W))
            comp = blur_disp.copy()
            comp[:, :split_x] = raw_disp[:, :split_x]

        rgb = cv2.cvtColor(comp, cv2.COLOR_BGR2RGB)
        self._prep_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.create_image(0, 0, image=self._prep_photo, anchor="nw")

        if self.prep_view == "wipe":
            split_x = int(round(self.wipe_ratio * CAM_DISP_W))
            canvas.create_line(split_x, 0, split_x, CAM_DISP_H, fill=PROBE, width=2)
            canvas.create_oval(
                split_x - 10, CAM_DISP_H // 2 - 10, split_x + 10, CAM_DISP_H // 2 + 10,
                fill=BG_DEEP, outline=PROBE, width=2,
            )
            canvas.create_text(split_x, CAM_DISP_H // 2, text="||", fill=PROBE, font=(FONT_MONO, -10, "bold"))
            self._draw_tag(canvas, 12, 16, "ẢNH GỐC", border_color=BORDER_STRONG, dx=0, dy=0, anchor="nw")
            self._draw_tag(
                canvas, CAM_DISP_W - 12, 16, self._blur_summary_text().upper(),
                border_color=PROBE, fg=PROBE, dx=0, dy=0, anchor="ne",
            )

    def _pick_uart_port(self) -> None:
        ports = list_serial_ports()
        menu = tk.Menu(
            self.root, tearoff=0, bg=BG_CARD, fg=TEXT_PRIMARY,
            activebackground=BG_HOVER, activeforeground=ACCENT_SOFT, font=(FONT_MONO, -11),
        )
        if not ports:
            menu.add_command(label="(Không tìm thấy cổng COM)", state="disabled")
        else:
            for p in ports:
                menu.add_command(label=p, command=lambda port=p: self._set_uart_port(port))
        x = self.btn_uart_port.winfo_rootx()
        y = self.btn_uart_port.winfo_rooty() + self.btn_uart_port.winfo_height()
        menu.tk_popup(x, y)

    def _set_uart_port(self, port: str) -> None:
        self.uart_port = port
        self._refresh_uart_ui()

    def _refresh_uart_ui(self) -> None:
        port_txt = f"{self.uart_port} ▾" if self.uart_port else "Chọn COM ▾"
        self.btn_uart_port._lbl.configure(text=port_txt)  # type: ignore[attr-defined]
        if self.uart.connected:
            self.uart_dot.itemconfig(self._uart_oval, fill=POSITIVE)
            self.btn_uart_toggle._lbl.configure(text="Ngắt")  # type: ignore[attr-defined]
        else:
            self.uart_dot.itemconfig(self._uart_oval, fill=TEXT_MUTED)
            self.btn_uart_toggle._lbl.configure(text="Kết nối")  # type: ignore[attr-defined]

    def _uart_home_angles(self) -> tuple[float, float]:
        lim = self.cfg.get("pantilt_limits_deg") or {}
        return float(lim.get("pan_offset", 90.0)), float(lim.get("tilt_offset", 90.0))

    def _toggle_uart(self) -> None:
        if self.uart.connected:
            pan_h, tilt_h = self._uart_home_angles()
            self.uart.close(pan_home=pan_h, tilt_home=tilt_h)
            self._refresh_uart_ui()
            self._set_status("Đã ngắt kết nối ESP32 (đã gửi lệnh tắt bơm F0)")
            return
        if not self.uart_port:
            ports = list_serial_ports()
            if ports:
                self.uart_port = ports[0]
            else:
                self._set_status("Chưa có cổng COM (kiểm tra cáp USB-C hoặc cài pyserial)", color=WARNING)
                return
        try:
            self.uart.connect(self.uart_port)
        except Exception as exc:
            self._refresh_uart_ui()
            self._set_status(str(exc), color=NEGATIVE)
            return
        self._refresh_uart_ui()
        self._set_status(f"Đã kết nối ESP32 qua {self.uart_port} (115200 baud)", color=POSITIVE)

    def _set_ctrl_mode(self, mode: str) -> None:
        if mode == self.ctrl_mode:
            return
        self.ctrl_mode = mode
        if mode == "auto":
            self.manual_pump = False  # Tránh bơm kẹt trạng thái bật khi trả về Tự động
            self._set_status("Đã chuyển sang chế độ TỰ ĐỘNG (AI bám lửa)")
        else:
            self.manual_pan = int(round(self._last_cmd_angles[0]))
            self.manual_tilt = int(round(min(150.0, self._last_cmd_angles[1])))
            self._set_status("Đã chuyển sang chế độ THỦ CÔNG (điều khiển tay Pan–Tilt & bơm)")
        self._refresh_dashboard_controls()

    def _on_manual_angle(self, key: str, value: int) -> None:
        if self.ctrl_mode != "manual":
            self.ctrl_mode = "manual"
        if key == "pan":
            self.manual_pan = int(value)
        else:
            self.manual_tilt = int(value)
        self._last_cmd_angles = (float(self.manual_pan), float(self.manual_tilt))
        self._refresh_dashboard_controls()

    def _toggle_manual_pump(self) -> None:
        if self.ctrl_mode != "manual":
            return
        if not self.manual_pump and not self.uart.connected:
            self._set_status("Chưa kết nối ESP32 — hãy chọn COM và bấm Kết nối trước khi bật bơm", color=WARNING)
            return
        self.manual_pump = not self.manual_pump
        self._refresh_dashboard_controls()
        if self.uart.connected:
            try:
                self.uart.send(float(self.manual_pan), float(self.manual_tilt), self.manual_pump)
            except RuntimeError as exc:
                self.manual_pump = False
                self._refresh_dashboard_controls()
                self._refresh_uart_ui()
                self._set_status(str(exc), color=NEGATIVE)
                return
        state_txt = "BẬT" if self.manual_pump else "TẮT"
        self._set_status(f"Bơm thủ công: {state_txt}", color=WARNING if self.manual_pump else TEXT_SECONDARY)

    def _go_home_now(self) -> None:
        pan_h, tilt_h = self._uart_home_angles()
        tilt_h = min(150.0, max(0.0, tilt_h))
        self.ctrl_mode = "manual"
        self.manual_pump = False
        self.manual_pan = int(round(pan_h))
        self.manual_tilt = int(round(tilt_h))
        self._last_cmd_angles = (float(self.manual_pan), float(self.manual_tilt))
        self._refresh_dashboard_controls()
        if self.uart.connected:
            try:
                self.uart.send(float(self.manual_pan), float(self.manual_tilt), False)
            except RuntimeError as exc:
                self._set_status(str(exc), color=NEGATIVE)
                return
        self._set_status(f"Đã đưa cụm về Home ({self.manual_pan}°, {self.manual_tilt}°) và tắt bơm")

    def _emergency_stop(self) -> None:
        pan_h, tilt_h = self._uart_home_angles()
        tilt_h = min(150.0, max(0.0, tilt_h))
        self.ctrl_mode = "manual"
        self.manual_pump = False
        self.manual_pan = int(round(pan_h))
        self.manual_tilt = int(round(tilt_h))
        self._last_cmd_angles = (float(self.manual_pan), float(self.manual_tilt))
        self._refresh_dashboard_controls()
        if self.uart.connected:
            try:
                self.uart.send(float(self.manual_pan), float(self.manual_tilt), False)
            except RuntimeError:
                pass
        self._set_status("DỪNG KHẨN CẤP: Đã tắt bơm & chuyển về Thủ công / Home", color=NEGATIVE)

    def _refresh_dashboard_controls(self) -> None:
        is_manual = self.ctrl_mode == "manual"
        self.lbl_dash_mode_badge.configure(
            text="THỦ CÔNG" if is_manual else "TỰ ĐỘNG",
            fg=WARNING if is_manual else POSITIVE,
        )
        self.btn_mode_auto._primary = not is_manual  # type: ignore[attr-defined]
        self.btn_mode_manual._primary = is_manual  # type: ignore[attr-defined]
        self._refresh_button_style(self.btn_mode_auto)
        self._refresh_button_style(self.btn_mode_manual)

        pump_on_ui = is_manual and self.manual_pump
        self.btn_dash_pump._active_warn = pump_on_ui  # type: ignore[attr-defined]
        self.btn_dash_pump._lbl.configure(text="BƠM: ĐANG BẬT" if pump_on_ui else "BƠM: ĐANG TẮT")  # type: ignore[attr-defined]
        self._set_button_enabled(self.btn_dash_pump, is_manual)

        self._dash_sliders["pan"]["set"](self.manual_pan)
        self._dash_sliders["tilt"]["set"](self.manual_tilt)
        self._dash_slider_lbls["pan"].configure(text=f"{self.manual_pan}°")
        self._dash_slider_lbls["tilt"].configure(text=f"{self.manual_tilt}°")
        self.lbl_dash_servo_badge.configure(text=f"Pan {self.manual_pan}° · Tilt {self.manual_tilt}°")

    def _step_pipeline(self) -> dict | None:
        """Chạy trọn dây chuyền Feat 2 -> 3 -> 4 -> 5 -> 6 -> 7 trên mọi tab (không ngắt heartbeat ESP32)."""
        if self.frame_base is None:
            return None

        prep_cfg = {**self.cfg, "blur_ksize": self.blur_ksize, "blur_sigma": self.blur_sigma}
        blurred = preprocess_frame(self.frame_base, prep_cfg)
        fire_cfg = (
            {"hsv": self.hsv, "morph_ksize": 0}
            if self.morph_ksize <= 1
            else {
                "hsv": self.hsv,
                "open_ksize": self.open_ksize,
                "close_ksize": self.morph_ksize,
                "core_v_min": self.core_v_min,
            }
        )
        fire_mask, hsv_mask = segment_fire(blurred, fire_cfg)
        target = find_fire_target(fire_mask, self.min_area)
        raw_pt = None if target is None else target["bottom_pt"]

        if self.paused and self.reader.is_live:
            confirmed = self.fire_tracker.streak >= self.confirm_frames
            stable_pt = (
                (float(np.median([p[0] for p in self.fire_tracker.history])),
                 float(np.median([p[1] for p in self.fire_tracker.history])))
                if self.fire_tracker.history else raw_pt
            )
        else:
            confirmed, stable_pt = self.fire_tracker.update(raw_pt)

        loc = None
        if stable_pt is not None and self.saved_H is not None:
            try:
                loc = localize_fire(
                    stable_pt, self.saved_H, get_camera_xyz_cm(self.cfg)
                )
            except ValueError:
                loc = None

        ang = None
        if loc is not None:
            try:
                ang = compute_pantilt_angles(
                    (loc["x_cm"], loc["y_cm"]),
                    get_pantilt_xyz_cm(self.cfg),
                    self.cfg.get("pantilt_limits_deg"),
                )
            except ValueError:
                ang = None

        if self.ctrl_mode == "manual":
            cmd_pan, cmd_tilt, cmd_fire = float(self.manual_pan), float(self.manual_tilt), self.manual_pump
        elif confirmed and ang is not None:
            self._last_cmd_angles = (ang["pan_deg"], ang["tilt_deg"])
            cmd_pan, cmd_tilt, cmd_fire = ang["pan_deg"], ang["tilt_deg"], True
        else:
            cmd_pan, cmd_tilt = self._last_cmd_angles
            cmd_fire = False

        if self.uart.connected:
            try:
                self.uart.send(cmd_pan, cmd_tilt, cmd_fire)
            except RuntimeError as exc:
                self._refresh_uart_ui()
                self.uart_dot.itemconfig(self._uart_oval, fill=NEGATIVE)
                self._set_status(str(exc), color=NEGATIVE)

        return {
            "blurred": blurred,
            "fire_mask": fire_mask,
            "hsv_mask": hsv_mask,
            "target": target,
            "raw_pt": raw_pt,
            "confirmed": confirmed,
            "stable_pt": stable_pt,
            "loc": loc,
            "ang": ang,
            "cmd_pan": cmd_pan,
            "cmd_tilt": cmd_tilt,
            "cmd_fire": cmd_fire,
        }

    def _render_fire_canvas(self, st: dict | None) -> None:
        canvas = self.fire_canvas
        canvas.delete("all")
        if st is None:
            canvas.create_text(
                CAM_DISP_W // 2, CAM_DISP_H // 2,
                text="Đang kết nối camera...", fill=TEXT_SECONDARY, font=(FONT_UI, -13),
            )
            return

        blurred = st["blurred"]
        fire_mask = st["fire_mask"]
        hsv_mask = st["hsv_mask"]
        target = st["target"]
        raw_pt = st["raw_pt"]
        confirmed = st["confirmed"]
        stable_pt = st["stable_pt"]
        loc = st["loc"]
        ang = st["ang"]
        cmd_pan = st["cmd_pan"]
        cmd_tilt = st["cmd_tilt"]
        active_mask = hsv_mask if self.fire_view == "hsv" else fire_mask

        count = int(cv2.countNonZero(active_mask))
        pct = 100.0 * count / max(active_mask.size, 1)
        self.lbl_fire_pixels.configure(
            text=f"{count:,} px ({pct:.2f}%)",
            fg=POSITIVE if confirmed else (WARNING if stable_pt is not None else TEXT_MUTED),
        )

        if loc is not None and ang is not None:
            clamp_note = " (kẹp)" if ang["clamped"] else ""
            meta_color = WARNING if (not confirmed or ang["clamped"]) else POSITIVE
            self.lbl_fire_meta_val.configure(
                text=(
                    f"X {loc['x_cm']:.1f} Y {loc['y_cm']:.1f} cm · "
                    f"Ds {loc['d_floor_cm']:.1f} D3D {loc['d_3d_cm']:.1f} · "
                    f"Pan {ang['pan_deg']:.1f}° Tilt {ang['tilt_deg']:.1f}°{clamp_note}"
                ),
                fg=meta_color,
            )
        elif stable_pt is not None and self.saved_H is None:
            self.lbl_fire_meta_val.configure(
                text="Chưa hiệu chuẩn Homography (H) — vào mục Hiệu chuẩn để định vị cm",
                fg=WARNING,
            )
        else:
            self.lbl_fire_meta_val.configure(
                text=f"{self._hsv_range_text()} · ≥{self.min_area}px² · N={self.median_window} K={self.confirm_frames}",
                fg=PROBE,
            )

        if self.mode == "dashboard":
            if confirmed and stable_pt is not None:
                self.lbl_dash_state.configure(text="BÁO CHÁY", fg=NEGATIVE)
            elif stable_pt is not None:
                streak = min(self.fire_tracker.streak, self.confirm_frames)
                self.lbl_dash_state.configure(text=f"CHỜ {streak}/{self.confirm_frames}", fg=WARNING)
            else:
                self.lbl_dash_state.configure(text="AN TOÀN", fg=POSITIVE)

            if loc is not None and ang is not None:
                self._dash_kpis["xy"].configure(text=f"{loc['x_cm']:.1f}, {loc['y_cm']:.1f}", fg=PROBE)
                self._dash_kpis["dist"].configure(text=f"{loc['d_floor_cm']:.0f} / {loc['d_3d_cm']:.0f} cm", fg=TEXT_PRIMARY)
                cl = "*" if ang["clamped"] else ""
                p_col = WARNING if ang["clamped"] else ACCENT_SOFT
                self._dash_kpis["pan"].configure(text=f"{ang['pan_deg']:.1f}°{cl}", fg=p_col)
                self._dash_kpis["tilt"].configure(text=f"{ang['tilt_deg']:.1f}°{cl}", fg=p_col)
            else:
                for k in ("xy", "dist", "pan", "tilt"):
                    self._dash_kpis[k].configure(text="—", fg=TEXT_MUTED)
            if self.ctrl_mode == "auto":
                ap, at = int(round(cmd_pan)), int(round(min(150.0, cmd_tilt)))
                self._dash_sliders["pan"]["set"](ap)
                self._dash_sliders["tilt"]["set"](at)
                self._dash_slider_lbls["pan"].configure(text=f"{ap}°")
                self._dash_slider_lbls["tilt"].configure(text=f"{at}°")
                self.lbl_dash_servo_badge.configure(text=f"Pan {ap}° · Tilt {at}°")

        if confirmed and stable_pt is not None:
            self.lbl_fire_track_val.configure(
                text=f"CHÁY · (û, v̂) = ({stable_pt[0]:.0f}, {stable_pt[1]:.0f}) px",
                fg=POSITIVE,
            )
            status_tag, status_color = "XÁC NHẬN CHÁY", POSITIVE
        elif stable_pt is not None:
            streak = min(self.fire_tracker.streak, self.confirm_frames)
            self.lbl_fire_track_val.configure(
                text=f"Xác nhận {streak}/{self.confirm_frames} · ({stable_pt[0]:.0f}, {stable_pt[1]:.0f}) px",
                fg=WARNING,
            )
            status_tag, status_color = f"CHỜ XÁC NHẬN {streak}/{self.confirm_frames}", WARNING
        else:
            self.lbl_fire_track_val.configure(text="Trạng thái: Chưa phát hiện", fg=TEXT_MUTED)
            status_tag, status_color = "KHÔNG CÓ LỬA", BORDER_STRONG

        if self.fire_view == "overlay":
            disp = cv2.resize(blurred, (CAM_DISP_W, CAM_DISP_H), interpolation=cv2.INTER_AREA)
            if self.mode == "dashboard" and self.saved_H is not None:
                disp = self._draw_blended_grid_cam(disp, self.saved_H, CAM_DISP_W, CAM_DISP_H)
            mask_d = cv2.resize(fire_mask, (CAM_DISP_W, CAM_DISP_H), interpolation=cv2.INTER_NEAREST)
            tint = disp.copy()
            tint[mask_d > 0] = BGR_ACCENT
            comp = cv2.addWeighted(tint, 0.44, disp, 0.56, 0)
            tag_text, tag_color = "LỚP PHỦ FIRE MASK", ACCENT
        else:
            mask_d = cv2.resize(active_mask, (CAM_DISP_W, CAM_DISP_H), interpolation=cv2.INTER_NEAREST)
            comp = np.full((CAM_DISP_H, CAM_DISP_W, 3), (16, 15, 15), dtype=np.uint8)
            comp[mask_d > 0] = (237, 237, 237)
            if self.mode == "dashboard" and self.saved_H is not None:
                H_inv = np.linalg.inv(self.saved_H)
                poly = project_world_to_pixel(self.world_pts, H_inv)
                poly[:, 0] *= CAM_DISP_W / self.frame_w
                poly[:, 1] *= CAM_DISP_H / self.frame_h
                cv2.polylines(comp, [np.round(poly).astype(np.int32)], True, BGR_ACCENT, 2, cv2.LINE_AA)
            tag_text = "FIRE MASK (SAU MORPH)" if self.fire_view == "mask" else "HSV THÔ (TRƯỚC MORPH)"
            tag_color = PROBE if self.fire_view == "mask" else BORDER_STRONG

        if self.fire_view != "hsv" and target is not None:
            box_bgr = BGR_POSITIVE if confirmed else BGR_WARNING
            sx, sy = CAM_DISP_W / self.frame_w, CAM_DISP_H / self.frame_h
            cnt = np.round(target["contour"].astype(np.float64) * [sx, sy]).astype(np.int32)
            cv2.drawContours(comp, [cnt], -1, box_bgr, 1, cv2.LINE_AA)
            x, y, w, h = target["bbox"]
            p1 = (int(round(x * sx)), int(round(y * sy)))
            p2 = (int(round((x + w) * sx)), int(round((y + h) * sy)))
            cv2.rectangle(comp, p1, p2, box_bgr, 2, cv2.LINE_AA)

        rgb = cv2.cvtColor(comp, cv2.COLOR_BGR2RGB)
        self._fire_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.create_image(0, 0, image=self._fire_photo, anchor="nw")
        self._draw_tag(canvas, 12, 16, tag_text, border_color=tag_color, fg=TEXT_PRIMARY, dx=0, dy=0, anchor="nw")

        if self.mode == "dashboard" and self.saved_H is not None:
            H_inv = np.linalg.inv(self.saved_H)
            corners_px = project_world_to_pixel(self.world_pts, H_inv)
            for i, (px, py) in enumerate(corners_px):
                dx, dy = self._frame_to_disp(float(px), float(py))
                canvas.create_oval(dx - 3, dy - 3, dx + 3, dy + 3, fill=ACCENT, outline=BG_DEEP, width=1)
                canvas.create_text(dx + 7, dy - 7, text=f"P{i + 1}", fill=ACCENT_SOFT, font=(FONT_MONO, -9, "bold"), anchor="w")

        if self.fire_view != "hsv":
            self._draw_tag(
                canvas, CAM_DISP_W - 12, 16, status_tag,
                border_color=status_color,
                fg=status_color if status_color != BORDER_STRONG else TEXT_MUTED,
                dx=0, dy=0, anchor="ne",
            )
            if raw_pt is not None:
                rx, ry = self._frame_to_disp(*raw_pt)
                canvas.create_oval(rx - 3, ry - 3, rx + 3, ry + 3, fill=TEXT_PRIMARY, outline=BG_DEEP, width=1)
            if stable_pt is not None:
                sx_p, sy_p = self._frame_to_disp(*stable_pt)
                pt_col = POSITIVE if confirmed else WARNING
                self._draw_reticle(canvas, sx_p, sy_p, pt_col, radius=6)
                lbl = (
                    f"({loc['x_cm']:.1f}, {loc['y_cm']:.1f}) cm"
                    if loc is not None
                    else f"({stable_pt[0]:.0f}, {stable_pt[1]:.0f})"
                )
                self._draw_tag(canvas, sx_p, sy_p, lbl, border_color=pt_col, fg=pt_col, dx=10, dy=12)

    def _render_frame(self) -> None:
        if not self.paused and self.reader.is_live:
            latest = self.reader.get_frame()
            if latest is not None:
                self.frame_base = latest

        # Luôn chạy pipeline trên mọi tab để không rớt tracking & heartbeat ESP32
        self._last_pipeline = self._step_pipeline()

        if self.mode == "team":
            return

        if self._is_prep_view():
            self._render_preprocess_canvas()
            return

        if self.mode in ("fire", "dashboard"):
            self._render_fire_canvas(self._last_pipeline)
            return

        if self.bev_expanded and self.mode == "calibrate":
            self._render_bev_canvas(
                self.bev_large_canvas, BEV_LARGE_W, BEV_LARGE_H, BEV_LARGE_PAD, detailed=True
            )
            self._render_camera_canvas(self.cam_mini_canvas, CAM_MINI_W, CAM_MINI_H, compact=True)
        else:
            self._render_camera_canvas(self.cam_canvas, CAM_DISP_W, CAM_DISP_H, compact=False)
            if self.mode == "calibrate":
                self._render_bev_canvas(self.bev_canvas, BEV_W, BEV_H, BEV_PAD, detailed=False)

    def _tick(self) -> None:
        if self._closed:
            return
        self._render_frame()
        self.root.after(30, self._tick)

    def _close(self) -> None:
        if self._closed:
            return
        self._closed = True
        pan_h, tilt_h = self._uart_home_angles()
        self.uart.close(pan_home=pan_h, tilt_home=tilt_h)
        self.reader.close()
        self.root.destroy()

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            pan_h, tilt_h = self._uart_home_angles()
            self.uart.close(pan_home=pan_h, tilt_home=tilt_h)
            self.reader.close()


def run_calibration_ui(
    source: str | None = None,
    cfg_path: Path = DEFAULT_CONFIG,
    initial_mode: str = "calibrate",
) -> None:
    """Khởi chạy cửa sổ hiệu chuẩn, kiểm tra Homography và tiền xử lý ảnh."""
    CalibrationApp(source=source, cfg_path=cfg_path, initial_mode=initial_mode).run()
