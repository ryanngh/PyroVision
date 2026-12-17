"""Giao diện hiệu chuẩn mặt phẳng sàn và kiểm tra Homography trực quan cho PyroVision."""

from __future__ import annotations

import ctypes
import threading
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

from pyrovision.camera import undistort_and_resize
from pyrovision.config import DEFAULT_CONFIG, load_config, save_config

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

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"

CAM_DISP_W, CAM_DISP_H = 896, 504
CAM_MINI_W, CAM_MINI_H = 336, 189
BEV_SIZE, BEV_PAD = 288, 28
BEV_LARGE_W, BEV_LARGE_H, BEV_LARGE_PAD = CAM_DISP_W, CAM_DISP_H, 44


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
                frame = undistort_and_resize(raw, self.cfg)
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
    """Cửa sổ hợp nhất hiệu chuẩn 4 điểm mốc và kiểm tra góc nhìn từ trên xuống."""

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

        self.mode = "verify" if (initial_mode == "verify" and self.saved_H is not None) else "calibrate"
        self.bev_expanded = False
        self.paused = False
        self.clicks: list[list[float]] = []
        self.pins_cm: list[tuple[float, float]] = []
        self.hover_cam_px: tuple[float, float] | None = None
        self.hover_cm: tuple[float, float] | None = None

        self._cam_photo: ImageTk.PhotoImage | None = None
        self._bev_photo: ImageTk.PhotoImage | None = None
        self._closed = False

        self.root = tk.Tk()
        self.root.title("PyroVision — Hiệu chuẩn mặt phẳng sàn")
        self.root.configure(bg=BG_PAGE)
        self.root.resizable(False, False)
        _enable_windows_polish(self.root)

        self._build_layout()
        self._bind_events()
        self._center_window(1304, 720)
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

    # ------------------------------------------------------------------
    # Dựng bố cục theo lưới 4px
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        # 1) Thanh tiêu đề trên cùng (56px)
        header = tk.Frame(self.root, bg=BG_DEEP, height=56)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        brand = tk.Frame(header, bg=BG_DEEP)
        brand.pack(side="left", padx=(20, 0), fill="y")

        mark = tk.Canvas(brand, width=18, height=18, bg=BG_DEEP, highlightthickness=0)
        mark.pack(side="left", pady=19)
        mark.create_rectangle(2, 2, 16, 16, outline=BORDER_STRONG, width=1)
        mark.create_line(9, 4, 9, 14, fill=TEXT_MUTED, width=1)
        mark.create_line(4, 9, 14, 9, fill=TEXT_MUTED, width=1)
        mark.create_oval(7, 7, 11, 11, fill=ACCENT, outline="")

        tk.Label(
            brand, text="PyroVision", bg=BG_DEEP, fg=TEXT_PRIMARY,
            font=(FONT_UI, -15, "bold"),
        ).pack(side="left", padx=(8, 0))
        tk.Label(
            brand, text="/", bg=BG_DEEP, fg=TEXT_DISABLED,
            font=(FONT_UI, -14),
        ).pack(side="left", padx=8)
        tk.Label(
            brand, text="Hiệu chuẩn mặt phẳng sàn", bg=BG_DEEP, fg=TEXT_SECONDARY,
            font=(FONT_UI, -13),
        ).pack(side="left")

        # Chuyển chế độ ở giữa
        seg_outer = tk.Frame(header, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        seg_outer.place(relx=0.5, rely=0.5, anchor="center")

        self.btn_mode_cal = self._make_segment_button(
            seg_outer, "Hiệu chuẩn", lambda: self._switch_mode("calibrate")
        )
        self.btn_mode_cal.pack(side="left", padx=(4, 2), pady=4)
        self.btn_mode_ver = self._make_segment_button(
            seg_outer, "Kiểm tra", lambda: self._switch_mode("verify")
        )
        self.btn_mode_ver.pack(side="left", padx=2, pady=4)
        self.btn_mode_set = self._make_segment_button(
            seg_outer, "Thông số", lambda: self._switch_mode("settings")
        )
        self.btn_mode_set.pack(side="left", padx=(2, 4), pady=4)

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

        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x", side="top")

        # 2) Thanh chân trang (40px) — pack trước body để luôn bám đáy
        footer = tk.Frame(self.root, bg=BG_DEEP, height=40)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x", side="bottom")

        self.lbl_footer_status = tk.Label(
            footer, text="", bg=BG_DEEP, fg=TEXT_SECONDARY, font=(FONT_UI, -12), anchor="w"
        )
        self.lbl_footer_status.pack(side="left", padx=(20, 0), fill="y")

        self.keycap_bar = tk.Frame(footer, bg=BG_DEEP)
        self.keycap_bar.pack(side="right", padx=(0, 20), fill="y")

        # 3) Vùng làm việc chính (padding 16px, 2 cột cao bằng nhau 592px)
        body = tk.Frame(self.root, bg=BG_PAGE)
        body.pack(fill="both", expand=True, padx=16, pady=16)

        # Cột trái: Khung chính (Camera 896×504 hoặc Bird's-Eye phóng to 488×488) (898 × 592)
        cam_card = tk.Frame(
            body, bg=BG_CARD, width=CAM_DISP_W + 2, height=592,
            highlightbackground=BORDER, highlightthickness=1,
        )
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
        tk.Frame(cam_card, bg=BORDER, height=1).pack(fill="x")

        self.main_stage = tk.Frame(cam_card, bg=BG_DEEP, width=CAM_DISP_W, height=CAM_DISP_H)
        self.main_stage.pack()
        self.main_stage.pack_propagate(False)

        self.cam_canvas = tk.Canvas(
            self.main_stage, width=CAM_DISP_W, height=CAM_DISP_H, bg=BG_DEEP,
            highlightthickness=0, cursor="crosshair",
        )
        self.cam_canvas.pack()

        self.bev_large_canvas = tk.Canvas(
            self.main_stage, width=BEV_LARGE_W, height=BEV_LARGE_H, bg=BG_DEEP,
            highlightthickness=0, cursor="crosshair",
        )

        tk.Frame(cam_card, bg=BORDER, height=1).pack(fill="x")
        cam_meta = tk.Frame(cam_card, bg=BG_SUB, height=46)
        cam_meta.pack(fill="x", side="bottom")
        cam_meta.pack_propagate(False)

        tk.Label(
            cam_meta, text="Tọa độ sàn", bg=BG_SUB, fg=TEXT_MUTED, font=(FONT_UI, -12)
        ).pack(side="left", padx=(16, 12))
        self.lbl_hover_world = tk.Label(
            cam_meta, text="X   —      Y   —", bg=BG_SUB, fg=TEXT_PRIMARY,
            font=(FONT_MONO, -13), anchor="w",
        )
        self.lbl_hover_world.pack(side="left")

        self.lbl_hover_px = tk.Label(
            cam_meta, text="Điểm ảnh   —", bg=BG_SUB, fg=TEXT_MUTED,
            font=(FONT_MONO, -12), anchor="e",
        )
        self.lbl_hover_px.pack(side="right", padx=16)

        # Cột phải: Góc nhìn từ trên xuống + Bảng thao tác (hoặc bảng Thông số) (360 × 592)
        side = tk.Frame(body, bg=BG_PAGE, width=360)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        self.side_main = tk.Frame(side, bg=BG_PAGE, width=360, height=592)
        self.side_main.pack_propagate(False)

        # Thẻ trên: Bird's-Eye View (360 × 352)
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
            bev_hdr, text="Góc nhìn từ trên xuống", bg=BG_CARD, fg=TEXT_PRIMARY,
            font=(FONT_UI, -13, "bold"),
        )
        self.lbl_side_title.pack(side="left", padx=(16, 0))
        self.btn_expand_bev = self._make_button(
            bev_hdr, "Phóng to", self._toggle_bev_expand, primary=False, width=72, height=24
        )
        self.btn_expand_bev._lbl.configure(font=(FONT_UI, -11))  # type: ignore[attr-defined]
        self.btn_expand_bev.pack(side="right", padx=(0, 12), pady=8)
        self.lbl_bev_span = tk.Label(
            bev_hdr, text="", bg=BG_CARD, fg=TEXT_MUTED,
            font=(FONT_MONO, -11),
        )
        self.lbl_bev_span.pack(side="right", padx=(0, 10))
        self._update_bev_span_label()
        tk.Frame(bev_card, bg=BORDER, height=1).pack(fill="x")

        self.bev_wrap = tk.Frame(bev_card, bg=BG_DEEP)
        self.bev_wrap.pack(fill="both", expand=True)
        self.bev_canvas = tk.Canvas(
            self.bev_wrap, width=BEV_SIZE, height=BEV_SIZE, bg=BG_DEEP,
            highlightthickness=0, cursor="crosshair",
        )
        self.bev_canvas.pack(pady=11)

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
        self._build_settings_column(side)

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
            btn_row, "Hiệu chuẩn lại", lambda: self._switch_mode("calibrate"), primary=False, width=160, height=34
        )
        self.btn_recal.pack(side="right")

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
        ent.bind("<Return>", lambda _e: self._apply_settings())
        return wrap, ent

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

        # Nhập nhanh hình chữ nhật (Rộng X, Sâu Y, Gốc X0, Gốc Y0)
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

        tk.Frame(body1, bg=BORDER, height=1).pack(fill="x", pady=(12, 10))

        # Bảng tọa độ trực tiếp 4 điểm P1..P4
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
            self.ent_world_pts.append((ex, ey))

        # Thẻ 2: Vị trí thiết bị Camera & Pan-Tilt (360 × 256)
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
            hdr2, text="X · Y · h (cm)", bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_MONO, -11)
        ).pack(side="right", padx=16)
        tk.Frame(card_dev, bg=BORDER, height=1).pack(fill="x")

        body2 = tk.Frame(card_dev, bg=BG_CARD)
        body2.pack(fill="both", expand=True, padx=16, pady=12)

        dev_hdr = tk.Frame(body2, bg=BG_CARD, height=18)
        dev_hdr.pack(fill="x", pady=(0, 4))
        dev_hdr.pack_propagate(False)
        for text, pad_l in (("Cao h", 8), ("Sâu Y", 8), ("Ngang X", 0)):
            cell = tk.Frame(dev_hdr, bg=BG_CARD, width=72, height=18)
            cell.pack(side="right", padx=(pad_l, 0))
            cell.pack_propagate(False)
            tk.Label(cell, text=text, bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_MONO, -11), anchor="e").pack(fill="both", expand=True, padx=(0, 8))

        self.ent_cam_xyz: list[tk.Entry] = []
        self.ent_pt_xyz: list[tk.Entry] = []
        for label, target in (("Camera", self.ent_cam_xyz), ("Pan-Tilt", self.ent_pt_xyz)):
            drow = tk.Frame(body2, bg=BG_CARD, height=32)
            drow.pack(fill="x", pady=4)
            drow.pack_propagate(False)
            tk.Label(drow, text=label, bg=BG_CARD, fg=TEXT_PRIMARY, font=(FONT_UI, -12), anchor="w").pack(side="left")
            entries = []
            for idx in range(3):
                eb, ent = self._make_entry(drow, width=72, height=28)
                eb.pack(side="right", padx=(8 if idx < 2 else 0, 0))
                entries.append(ent)
            # Pack side='right' đảo thứ tự hiển thị -> đảo lại để đúng [X, Y, h]
            target.extend(reversed(entries))

        tk.Label(
            body2,
            text="Đo theo gốc O tại P1 · Nhập Y âm nếu đặt trước cạnh P1–P2",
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
        cam_xyz = self.cfg.get("camera_xyz_cm", [25.0, 0.0, 60.0])
        pt_xyz = self.cfg.get("pantilt_xyz_cm", [25.0, 20.0, 40.0])
        for ent, val in zip(self.ent_cam_xyz, cam_xyz):
            self._set_entry_val(ent, float(val))
        for ent, val in zip(self.ent_pt_xyz, pt_xyz):
            self._set_entry_val(ent, float(val))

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

    def _parse_float(self, ent: tk.Entry, label: str) -> float:
        raw = ent.get().strip().replace(",", ".")
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"Giá trị không hợp lệ ở mục {label}") from exc

    def _apply_settings(self) -> None:
        try:
            new_world = [
                [self._parse_float(ex, f"P{i + 1}.X"), self._parse_float(ey, f"P{i + 1}.Y")]
                for i, (ex, ey) in enumerate(self.ent_world_pts)
            ]
            if _polygon_area(new_world) < 1e-3:
                raise ValueError("4 điểm mốc P1–P4 đang thẳng hàng hoặc diện tích bằng 0")
            new_cam = [
                self._parse_float(self.ent_cam_xyz[0], "Camera X"),
                self._parse_float(self.ent_cam_xyz[1], "Camera Y"),
                self._parse_float(self.ent_cam_xyz[2], "Camera h"),
            ]
            new_pt = [
                self._parse_float(self.ent_pt_xyz[0], "Pan-Tilt X"),
                self._parse_float(self.ent_pt_xyz[1], "Pan-Tilt Y"),
                self._parse_float(self.ent_pt_xyz[2], "Pan-Tilt h"),
            ]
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
        self.cfg["camera_xyz_cm"] = new_cam
        self.cfg["pantilt_xyz_cm"] = new_pt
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

        if self.mode == "calibrate":
            items = [
                ("Space", "Tạm dừng"),
                ("F", "Thu nhỏ" if self.bev_expanded else "Phóng to"),
                ("R", "Chọn lại"),
                ("Enter", "Lưu"),
                ("Q", "Thoát"),
            ]
        elif self.mode == "verify":
            items = [
                ("Space", "Tạm dừng"),
                ("F", "Thu nhỏ" if self.bev_expanded else "Phóng to"),
                ("C", "Xóa ghim"),
                ("Q", "Thoát"),
            ]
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
        self.root.bind("<f>", guard(lambda: self._toggle_bev_expand() if self.mode != "settings" else None))
        self.root.bind("<F>", guard(lambda: self._toggle_bev_expand() if self.mode != "settings" else None))
        self.root.bind("<r>", guard(lambda: self._reset_clicks() if self.mode == "calibrate" else None))
        self.root.bind("<R>", guard(lambda: self._reset_clicks() if self.mode == "calibrate" else None))
        self.root.bind("<Return>", guard(lambda: self._save_calibration() if self.mode == "calibrate" else None))
        self.root.bind("<c>", guard(lambda: self._clear_pins() if self.mode == "verify" else None))
        self.root.bind("<C>", guard(lambda: self._clear_pins() if self.mode == "verify" else None))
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
            (self.bev_canvas, BEV_SIZE, BEV_SIZE, BEV_PAD),
            (self.bev_large_canvas, BEV_LARGE_W, BEV_LARGE_H, BEV_LARGE_PAD),
        ):
            canvas.bind("<Motion>", lambda e, bw=w, bh=h, p=pd: self._on_bev_motion(e, bw, bh, p))
            canvas.bind("<Leave>", self._on_mouse_leave)
            canvas.bind("<Button-1>", lambda e, bw=w, bh=h, p=pd: self._on_bev_click(e, bw, bh, p))

    def _active_H(self) -> np.ndarray | None:
        if self.mode == "calibrate":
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
        fx, fy = self._disp_to_frame(event.x, event.y, disp_w, disp_h)
        self.hover_cam_px = (fx, fy)
        H = self._active_H()
        self.hover_cm = pixel_to_world(fx, fy, H) if H is not None else None
        self._update_hover_readout()

    def _on_bev_motion(
        self, event, width_px: int = BEV_SIZE, height_px: int = BEV_SIZE, pad_px: int = BEV_PAD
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
        if self.mode == "settings":
            return
        fx, fy = self._disp_to_frame(event.x, event.y, disp_w, disp_h)
        if self.mode == "calibrate":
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
        self, event, width_px: int = BEV_SIZE, height_px: int = BEV_SIZE, pad_px: int = BEV_PAD
    ) -> None:
        self.root.focus_set()
        if self.mode != "verify":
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
    def _switch_mode(self, mode: str) -> None:
        if mode == "verify" and self.saved_H is None:
            self._set_status("Chưa có ma trận Homography — hãy chọn đủ 4 điểm mốc và lưu trước", color=WARNING)
            return
        self.mode = mode
        for btn, active in (
            (self.btn_mode_cal, mode == "calibrate"),
            (self.btn_mode_ver, mode == "verify"),
            (self.btn_mode_set, mode == "settings"),
        ):
            btn.configure(
                bg=BG_RAISED if active else BG_CARD,
                fg=TEXT_PRIMARY if active else TEXT_MUTED,
                font=(FONT_UI, -12, "bold" if active else "normal"),
                highlightbackground=BORDER_STRONG if active else BG_CARD,
                highlightthickness=1,
            )

        self.side_main.pack_forget()
        self.side_settings.pack_forget()
        if mode == "settings":
            self.bev_expanded = False
            self._sync_stage_views()
            self._load_settings_inputs()
            self.side_settings.pack(fill="both", expand=True)
        else:
            self.side_main.pack(fill="both", expand=True)
            self.panel_cal.pack_forget()
            self.panel_ver.pack_forget()
            if mode == "calibrate":
                self.panel_cal.pack(fill="both", expand=True)
                self._refresh_calibrate_panel()
            else:
                self.panel_ver.pack(fill="both", expand=True)
                self._refresh_verify_panel()
            self._sync_stage_views()
        self._render_keycaps()

    def _toggle_bev_expand(self) -> None:
        if self.mode == "settings":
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
        self.bev_canvas.pack_forget()
        self.cam_mini_canvas.pack_forget()
        self.btn_collapse_bev.pack_forget()
        self.btn_expand_bev.pack_forget()
        self.lbl_main_meta.pack_forget()
        self.lbl_bev_span.pack_forget()

        if self.bev_expanded and self.mode != "settings":
            self.lbl_main_title.configure(text="Góc nhìn từ trên xuống")
            self.lbl_main_meta.configure(text=span_txt)
            self.btn_collapse_bev.pack(side="right", padx=(0, 12), pady=8)
            self.lbl_main_meta.pack(side="right", padx=(0, 12))
            self.bev_large_canvas.pack()

            self.lbl_side_title.configure(text=self._source_label())
            self.lbl_bev_span.configure(text=f"{self.frame_w} × {self.frame_h}")
            self.lbl_bev_span.pack(side="right", padx=(0, 16))
            self.cam_mini_canvas.pack(pady=60)
        else:
            self.lbl_main_title.configure(text=self._source_label())
            self.lbl_main_meta.configure(text=f"{self.frame_w} × {self.frame_h} px")
            self.lbl_main_meta.pack(side="right", padx=16)
            self.cam_canvas.pack()

            self.lbl_side_title.configure(text="Góc nhìn từ trên xuống")
            self.lbl_bev_span.configure(text=span_txt)
            self.btn_expand_bev.pack(side="right", padx=(0, 12), pady=8)
            self.lbl_bev_span.pack(side="right", padx=(0, 10))
            self.bev_canvas.pack(pady=11)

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
        out = cv2.addWeighted(overlay, 0.48, bgr, 0.52, 0)

        poly = project_world_to_pixel(self.world_pts, H_inv)
        poly[:, 0] *= sx
        poly[:, 1] *= sy
        thickness = 2 if disp_w >= 600 else 1
        cv2.polylines(out, [np.round(poly).astype(np.int32)], True, BGR_ACCENT, thickness, cv2.LINE_AA)
        return out

    def _draw_blended_bev(
        self, raw_bgr: np.ndarray, H: np.ndarray, width_px: int, height_px: int, pad_px: int
    ) -> tuple[np.ndarray, dict]:
        bev_info = build_bev_transform(self.world_pts, H, width_px, pad_px, height_px=height_px)
        warped = cv2.warpPerspective(
            raw_bgr, bev_info["M_bev"], (width_px, height_px), borderValue=(15, 15, 16)
        )
        x0, y0, x1, y1 = bev_info["bounds"]
        w2b = bev_info["world_to_bev"]

        step_x = _grid_step(max(x1 - x0, 1.0))
        step_y = _grid_step(max(y1 - y0, 1.0))
        overlay = warped.copy()
        for x in np.arange(x0, x1 + 1e-6, step_x):
            p1, p2 = w2b(x, y0), w2b(x, y1)
            cv2.line(overlay, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), BGR_GRID, 1, cv2.LINE_AA)
        for y in np.arange(y0, y1 + 1e-6, step_y):
            p1, p2 = w2b(x0, y), w2b(x1, y)
            cv2.line(overlay, (int(round(p1[0])), int(round(p1[1]))), (int(round(p2[0])), int(round(p2[1]))), BGR_GRID, 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.48, warped, 0.52, 0)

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
        if H is not None and (self.mode in ("verify", "settings") or self.preview_H is not None):
            disp_bgr = self._draw_blended_grid_cam(disp_bgr, H, disp_w, disp_h)

        rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
        self._cam_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.create_image(0, 0, image=self._cam_photo, anchor="nw")

        if self.mode == "calibrate":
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
        self, canvas: tk.Canvas, width_px: int, height_px: int, pad_px: int, detailed: bool
    ) -> None:
        canvas.delete("all")
        H = self._active_H()
        if self.frame_base is None or H is None:
            msg = (
                f"Đang chọn điểm mốc ({len(self.clicks)}/{self.n_pts})"
                if self.mode == "calibrate" and len(self.clicks) > 0
                else "Chọn đủ 4 điểm mốc để dựng bản đồ sàn"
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
        step_x = _grid_step(max(x1 - x0, 1.0))
        step_y = _grid_step(max(y1 - y0, 1.0))
        tick_off = 20 if detailed else 14
        tick_font = (FONT_MONO, -11 if detailed else -10)
        for x in np.arange(x0, x1 + 1e-6, step_x):
            bx, by = w2b(x, y0)
            canvas.create_text(bx, by + tick_off, text=f"{x:.0f}", fill=TEXT_SECONDARY, font=tick_font)
        for y in np.arange(y0, y1 + 1e-6, step_y):
            bx, by = w2b(x0, y)
            canvas.create_text(bx - tick_off, by, text=f"{y:.0f}", fill=TEXT_SECONDARY, font=tick_font)

        mx, my = w2b((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        arm = 8 if detailed else 6
        canvas.create_line(mx - arm, my, mx + arm, my, fill=ACCENT, width=1)
        canvas.create_line(mx, my - arm, mx, my + arm, fill=ACCENT, width=1)

        cx_cm, cy_cm = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        for i, (wx, wy) in enumerate(self.world_pts):
            bx, by = w2b(wx, wy)
            r = 4 if detailed else 3
            canvas.create_oval(bx - r, by - r, bx + r, by + r, fill=ACCENT, outline=BG_DEEP, width=1)
            is_right = wx >= cx_cm
            is_top = wy >= cy_cm
            lbl = f"P{i + 1} ({_fmt_input(wx)}, {_fmt_input(wy)})" if detailed else f"P{i + 1}"
            self._draw_tag(
                canvas, bx, by, lbl, border_color=ACCENT, fg=ACCENT_SOFT,
                dx=-10 if is_right else 10, dy=14 if is_top else -14,
                anchor="e" if is_right else "w",
            )

        if self.mode == "verify":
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

    def _render_frame(self) -> None:
        if not self.paused and self.reader.is_live:
            latest = self.reader.get_frame()
            if latest is not None:
                self.frame_base = latest

        if self.bev_expanded and self.mode != "settings":
            self._render_bev_canvas(
                self.bev_large_canvas, BEV_LARGE_W, BEV_LARGE_H, BEV_LARGE_PAD, detailed=True
            )
            self._render_camera_canvas(self.cam_mini_canvas, CAM_MINI_W, CAM_MINI_H, compact=True)
        else:
            self._render_camera_canvas(self.cam_canvas, CAM_DISP_W, CAM_DISP_H, compact=False)
            if self.mode != "settings":
                self._render_bev_canvas(self.bev_canvas, BEV_SIZE, BEV_SIZE, BEV_PAD, detailed=False)

    def _tick(self) -> None:
        if self._closed:
            return
        self._render_frame()
        self.root.after(30, self._tick)

    def _close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.reader.close()
        self.root.destroy()

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.reader.close()


def run_calibration_ui(
    source: str | None = None,
    cfg_path: Path = DEFAULT_CONFIG,
    initial_mode: str = "calibrate",
) -> None:
    """Khởi chạy cửa sổ hiệu chuẩn và kiểm tra Homography mặt phẳng sàn."""
    CalibrationApp(source=source, cfg_path=cfg_path, initial_mode=initial_mode).run()
