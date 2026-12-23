"""Cầu nối truyền thông UART (Laptop -> ESP32) với rate-limit, deadband và heartbeat."""

from __future__ import annotations

import math
import time


def list_serial_ports() -> list[str]:
    """Liệt kê các cổng COM khả dụng (trả về danh sách rỗng nếu chưa cài pyserial)."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return []
    return [p.device for p in list_ports.comports()]


def format_command(pan_deg: float, tilt_deg: float, fire: bool) -> str:
    """Đóng gói lệnh UART gọn nhẹ: P<pan>,T<tilt>,F<0|1>\\n (dễ parse trên ESP32)."""
    pan, tilt = float(pan_deg), float(tilt_deg)
    if not (math.isfinite(pan) and math.isfinite(tilt)):
        raise ValueError("Góc Pan/Tilt phải là số hữu hạn.")
    pan = min(180.0, max(0.0, pan))
    tilt = min(180.0, max(0.0, tilt))
    return f"P{pan:.1f},T{tilt:.1f},F{1 if fire else 0}\n"


class SerialBridge:
    """Quản lý kết nối Serial UART tới ESP32 với rate-limit, deadband và heartbeat."""

    def __init__(
        self,
        baudrate: int = 115200,
        min_interval_s: float = 0.05,
        deadband_deg: float = 1.0,
        heartbeat_s: float = 0.5,
        clock=time.monotonic,
    ):
        self.baudrate = int(baudrate)
        self.min_interval_s = float(min_interval_s)
        self.deadband_deg = float(deadband_deg)
        self.heartbeat_s = float(heartbeat_s)
        self._clock = clock
        self._ser = None
        self.port: str | None = None
        self._last_sent: tuple[float, float, bool] | None = None
        self._last_ts: float = 0.0

    @property
    def connected(self) -> bool:
        return self._ser is not None

    def connect(self, port: str, baudrate: int | None = None) -> None:
        port = str(port).strip()
        if not port:
            raise ValueError("Chưa chọn cổng COM.")
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("Chưa cài pyserial (chạy: py -3.14 -m pip install pyserial).") from exc

        self.close()
        baud = self.baudrate if baudrate is None else int(baudrate)
        # ponytail: ghi đồng bộ không hàng đợi; tách thread ghi nếu baud thấp gây khựng UI
        # Tắt DTR/RTS trước khi open() để CP2102 không auto-reset ESP32 khi bấm Kết nối
        ser = serial.Serial()
        ser.port = port
        ser.baudrate = baud
        ser.timeout = 0.05
        ser.write_timeout = 0.1
        ser.dtr = False
        ser.rts = False
        ser.open()
        self._ser = ser
        self.port = port
        self._last_sent = None
        self._last_ts = 0.0

    def _write_raw(self, payload: str) -> None:
        assert self._ser is not None
        self._ser.write(payload.encode("ascii"))

    def send(self, pan_deg: float, tilt_deg: float, fire: bool) -> bool:
        """Gửi lệnh theo rate-limit/deadband/heartbeat; trả về True nếu thực sự đã ghi ra UART."""
        if self._ser is None:
            return False

        pan, tilt = float(pan_deg), float(tilt_deg)
        if not (math.isfinite(pan) and math.isfinite(tilt)):
            raise ValueError("Góc Pan/Tilt phải là số hữu hạn.")
        pan = min(180.0, max(0.0, pan))
        tilt = min(180.0, max(0.0, tilt))
        fire_b = bool(fire)

        now = self._clock()
        if self._last_sent is not None:
            prev_pan, prev_tilt, prev_fire = self._last_sent
            dt = now - self._last_ts
            fire_changed = fire_b != prev_fire
            angle_moved = abs(pan - prev_pan) >= self.deadband_deg or abs(tilt - prev_tilt) >= self.deadband_deg
            heartbeat_due = dt >= self.heartbeat_s
            if not fire_changed and not heartbeat_due:
                if dt < self.min_interval_s or not angle_moved:
                    return False

        payload = format_command(pan, tilt, fire_b)
        try:
            self._write_raw(payload)
        except Exception as exc:
            self.close(send_safe=False)
            raise RuntimeError(f"Mất kết nối UART: {exc}") from exc

        self._last_sent = (pan, tilt, fire_b)
        self._last_ts = now
        return True

    def close(self, send_safe: bool = True, pan_home: float = 90.0, tilt_home: float = 90.0) -> None:
        if self._ser is None:
            return
        ser = self._ser
        self._ser = None
        self.port = None
        self._last_sent = None
        try:
            if send_safe:
                ser.write(format_command(pan_home, tilt_home, False).encode("ascii"))
        except Exception:
            pass
        try:
            ser.close()
        except Exception:
            pass
