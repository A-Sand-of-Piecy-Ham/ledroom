"""Colour, strip geometry and the current cap. Stubs for M1."""

from __future__ import annotations

import numpy as np


def hsv_to_rgb(h, s, v) -> np.ndarray:
    """Convert HSV to RGB.

    h, s, v: scalars or equal-length 1-D arrays; h in turns (0..1, wraps, so 1.25
    equals 0.25), s and v in 0..1 (clipped). Returns (N, 3) uint8, rounded to
    nearest; a scalar input gives N = 1. h=0 is red, 1/3 green, 2/3 blue.
    """
    raise NotImplementedError("M1: hsv_to_rgb")


def led_positions(path, count: int) -> np.ndarray:
    """Room (x, y) of every LED, evenly spaced by arc length along a polyline.

    path: sequence of (x, y), at least two points. LED 0 is at path[0], LED
    count-1 at path[-1]; count == 1 puts the one LED at path[0]. Returns
    (count, 2) float. Raises ValueError if the path has zero length.
    """
    raise NotImplementedError("M1: led_positions")


def estimate_current_a(rgb: np.ndarray, ma_per_channel: float, idle_ma_per_led: float) -> float:
    """Estimated strip current, amps: sum(rgb)/255 * ma_per_channel + N * idle, / 1000."""
    raise NotImplementedError("M1: estimate_current_a")


def limit_current(
    rgb: np.ndarray, max_current_a: float, ma_per_channel: float, idle_ma_per_led: float
) -> np.ndarray:
    """Scale a frame uniformly so its estimated current is at most max_current_a.

    rgb: (N, 3) uint8. Returns a new (N, 3) uint8 array; the input is unchanged.
    A frame already under the cap comes back equal. Scaling keeps hue: every
    channel is multiplied by the same factor and floored, so the result never
    exceeds the cap. If the idle current alone exceeds the cap, returns all zeros.
    """
    raise NotImplementedError("M1: limit_current")
