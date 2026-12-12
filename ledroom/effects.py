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


def rainbow(count: int, t: float, speed_hz: float = 0.1, cycles: float = 1.0) -> np.ndarray:
    """Test effect (dumb): a rainbow scrolling along the strip.

    LED i has hue (i / count * cycles - t * speed_hz) mod 1, saturation 1,
    value 1 (hsv_to_rgb). As t grows the pattern moves toward higher indices:
    shifting t by dt moves it count * speed_hz * dt / cycles LEDs.
    """
    # Rounded to 1e-9 turn: equal hues reached by different shifts must give equal bytes,
    # and float jitter at a .5 LED value would otherwise flip the rounding.
    hue = np.round((np.arange(count) / count * cycles - t * speed_hz) % 1.0, 9)
    return hsv_to_rgb(hue, 1.0, 1.0)


def chase(
    count: int, t: float, speed_leds_s: float = 30.0, length: int = 10, color=(255, 255, 255)
) -> np.ndarray:
    """Test effect (dumb): a lit tail running along the strip, wrapping at the end.

    head = floor(t * speed_leds_s) mod count. The LED k steps behind the head
    (index (head - k) mod count, k = 0..length-1) is color * (1 - k / length),
    rounded; every other LED is 0. Shows the strip's direction (the head moves
    toward higher indices) and any dead LED.
    """
    out = np.zeros((count, 3), np.uint8)
    head = int(np.floor(t * speed_leds_s)) % count
    c = np.asarray(color, dtype=float)
    # Far end first, so when length > count the head's own write comes last and stays full.
    for k in range(length - 1, -1, -1):
        out[(head - k) % count] = np.round(c * (1.0 - k / length)).astype(np.uint8)
    return out


def vu(count: int, level: float, color_lo=(0, 255, 0), color_hi=(255, 0, 0)) -> np.ndarray:
    """Test effect (reactive): a level bar growing from LED 0.

    level is clipped to 0..1. The first round(level * count) LEDs are lit; LED i
    is color_lo + (color_hi - color_lo) * i / (count - 1), rounded (count 1:
    color_lo). The rest are 0.
    """
    out = np.zeros((count, 3), np.uint8)
    if count == 0:
        return out
    lv = min(max(float(level), 0.0), 1.0)
    lit = int(round(lv * count))
    frac = np.arange(count) / (count - 1) if count > 1 else np.zeros(count)
    lo = np.asarray(color_lo, dtype=float)
    hi = np.asarray(color_hi, dtype=float)
    grad = np.round(lo + (hi - lo) * frac[:, None]).astype(np.uint8)
    out[:lit] = grad[:lit]
    return out


def flash(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Onset accent: move every channel toward 255 by 0.6 * strength (0..1, clipped).

    Returns a new array: rgb + (255 - rgb) * 0.6 * strength, rounded to uint8.
    """
    s = min(max(float(strength), 0.0), 1.0)
    r = np.asarray(rgb, dtype=float)
    return np.round(r + (255.0 - r) * 0.6 * s).astype(np.uint8)
