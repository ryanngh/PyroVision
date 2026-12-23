"""Mô-đun phân vùng lửa, trích xuất điểm đáy và lọc ổn định theo thời gian."""

from .fire_mask import DEFAULT_HSV, DEFAULT_MORPH_KSIZE, segment_fire
from .tracker import (
    DEFAULT_CONFIRM_FRAMES,
    DEFAULT_MEDIAN_WINDOW,
    DEFAULT_MIN_AREA,
    FireTracker,
    find_fire_target,
)

__all__ = [
    "DEFAULT_CONFIRM_FRAMES",
    "DEFAULT_HSV",
    "DEFAULT_MEDIAN_WINDOW",
    "DEFAULT_MIN_AREA",
    "DEFAULT_MORPH_KSIZE",
    "FireTracker",
    "find_fire_target",
    "segment_fire",
]
