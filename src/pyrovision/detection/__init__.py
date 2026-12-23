"""Mô-đun phân vùng lửa, trích xuất điểm đáy và lọc ổn định theo thời gian."""

from .fire_mask import (
    DEFAULT_CLOSE_KSIZE,
    DEFAULT_CORE_V_MIN,
    DEFAULT_HSV,
    DEFAULT_MORPH_KSIZE,
    DEFAULT_OPEN_KSIZE,
    segment_fire,
)
from .tracker import (
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_MEDIAN_WINDOW,
    DEFAULT_MIN_AREA,
    FireTracker,
    find_fire_target,
)

__all__ = [
    "DEFAULT_CLOSE_KSIZE",
    "DEFAULT_CONFIRM_FRAMES",
    "DEFAULT_CORE_V_MIN",
    "DEFAULT_HSV",
    "DEFAULT_MEDIAN_WINDOW",
    "DEFAULT_MIN_AREA",
    "DEFAULT_MORPH_KSIZE",
    "DEFAULT_OPEN_KSIZE",
    "FireTracker",
    "find_fire_target",
    "segment_fire",
]
