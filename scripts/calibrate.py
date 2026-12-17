"""Công cụ dòng lệnh hiệu chuẩn và kiểm tra mặt phẳng sàn (Homography)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pyrovision.calibration import run_calibration_ui
from pyrovision.config import DEFAULT_CONFIG


def main() -> None:
    p = argparse.ArgumentParser(description="PyroVision — Hiệu chuẩn và kiểm tra mặt phẳng sàn")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Đường dẫn tệp config.json")
    p.add_argument(
        "--source",
        default=None,
        help="Nguồn hình ('0'/'1', 'sony', 'dshow:<tên>' hoặc đường dẫn ảnh). Bỏ trống sẽ lấy từ config.json",
    )
    p.add_argument("--verify", action="store_true", help="Mở thẳng chế độ kiểm tra tọa độ và góc nhìn từ trên xuống")
    args = p.parse_args()
    run_calibration_ui(args.source, args.config, initial_mode="verify" if args.verify else "calibrate")


if __name__ == "__main__":
    main()
