"""Effects: pure functions that return one (N, 3) uint8 frame.

No effect keeps state or reads the clock; the app passes t and features in.
`markers` is implemented in the frame (M0); the rest are stubs for M1.
"""

from __future__ import annotations

import numpy as np

from ledroom.leds import hsv_to_rgb

MARKER_FIRST = (255, 0, 0)  # LED 0: red, so the strip's start is visible
MARKER_50 = (0, 255, 0)  # every 50th LED: green
MARKER_10 = (40, 40, 40)  # every other 10th LED: dim white


def markers(count: int) -> np.ndarray:
    """Calibration pattern for counting LEDs and checking the strip's direction."""
    rgb = np.zeros((count, 3), np.uint8)
    rgb[10::10] = MARKER_10
    rgb[50::50] = MARKER_50
    rgb[0] = MARKER_FIRST
    return rgb


def solid(count: int, color) -> np.ndarray:
    """Every LED one colour. color: (r, g, b) 0..255."""
    return np.tile(np.asarray(color, dtype=np.uint8), (count, 1))


def spectrum(levels, count: int) -> np.ndarray:
    """Music bars: the strip split into len(levels) equal segments, in band order.

    levels: (B,) floats 0..1 (clipped), lowest band first, LED 0 first.
    Segment b has hue b / B * 0.75 (red to violet), saturation 1 and value
    levels[b]. When count is not a multiple of B, segment b covers LEDs
    floor(b*count/B) up to floor((b+1)*count/B).
    """
    lv = np.clip(np.asarray(levels, dtype=float), 0.0, 1.0)
    bands = lv.shape[0]
    out = np.zeros((count, 3), np.uint8)
    for b in range(bands):
        lo = b * count // bands
        hi = (b + 1) * count // bands
        out[lo:hi] = hsv_to_rgb(b / bands * 0.75, 1.0, lv[b])[0]
    return out


def spotlight(led_xy: np.ndarray, target_xy, width_m: float, color, background) -> np.ndarray:
    """Light the LEDs nearest a room point.

    Each LED is background + (color - background) * exp(-d^2 / (2 width_m^2)),
    d = distance from the LED to target_xy, rounded to uint8. led_xy: (N, 2).
    """
    d2 = np.sum((np.asarray(led_xy, dtype=float) - np.asarray(target_xy, dtype=float)) ** 2, axis=1)
    w = np.exp(-d2 / (2.0 * width_m**2))[:, None]
    bg = np.asarray(background, dtype=float)
    c = np.asarray(color, dtype=float)
    return np.round(bg + (c - bg) * w).astype(np.uint8)


def breathe(count: int, t: float, color, period_s: float = 4.0) -> np.ndarray:
    """Idle glow: solid colour scaled by 0.1 + 0.9 * (0.5 - 0.5 cos(2 pi t / period_s))."""
    f = 0.1 + 0.9 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t / period_s))
    rgb = np.round(np.asarray(color, dtype=float) * f).astype(np.uint8)
    return np.tile(rgb, (count, 1))


def flash(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Onset accent: move every channel toward 255 by 0.6 * strength (0..1, clipped).

    Returns a new array: rgb + (255 - rgb) * 0.6 * strength, rounded to uint8.
    """
    s = min(max(float(strength), 0.0), 1.0)
    r = np.asarray(rgb, dtype=float)
    return np.round(r + (255.0 - r) * 0.6 * s).astype(np.uint8)
