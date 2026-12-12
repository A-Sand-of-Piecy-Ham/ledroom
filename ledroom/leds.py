"""Colour, strip geometry and the current cap. Stubs for M1."""

from __future__ import annotations

import numpy as np


def hsv_to_rgb(h, s, v) -> np.ndarray:
    """Convert HSV to RGB.

    h, s, v: scalars or equal-length 1-D arrays; h in turns (0..1, wraps, so 1.25
    equals 0.25), s and v in 0..1 (clipped). Returns (N, 3) uint8, rounded to
    nearest; a scalar input gives N = 1. h=0 is red, 1/3 green, 2/3 blue.
    """
    h, s, v = (np.asarray(a, dtype=float) for a in (h, s, v))
    h, s, v = (a.reshape(-1) for a in np.broadcast_arrays(h, s, v))
    h = h % 1.0
    s = np.clip(s, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)
    hh = h * 6.0
    sector = np.floor(hh).astype(int) % 6
    f = hh - np.floor(hh)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    # One (r, g, b) candidate per sector, each of shape (N, 3); each pixel picks its own.
    sectors = ((v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q))
    cands = np.stack([np.stack(c, axis=-1) for c in sectors])
    rgb = cands[sector, np.arange(sector.size)]
    return np.round(rgb * 255.0).astype(np.uint8)


def led_positions(path, count: int) -> np.ndarray:
    """Room (x, y) of every LED, evenly spaced by arc length along a polyline.

    path: sequence of (x, y), at least two points. LED 0 is at path[0], LED
    count-1 at path[-1]; count == 1 puts the one LED at path[0]. Returns
    (count, 2) float. Raises ValueError if the path has zero length.
    """
    pts = np.asarray(path, dtype=float)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
    if arc[-1] == 0.0:
        raise ValueError("led_positions: path has zero length")
    s = np.linspace(0.0, arc[-1], count)
    return np.stack([np.interp(s, arc, pts[:, 0]), np.interp(s, arc, pts[:, 1])], axis=1)


def estimate_current_a(rgb: np.ndarray, ma_per_channel: float, idle_ma_per_led: float) -> float:
    """Estimated strip current, amps: sum(rgb)/255 * ma_per_channel + N * idle, / 1000."""
    channel_ma = float(np.sum(rgb, dtype=np.float64)) / 255.0 * ma_per_channel
    return (channel_ma + rgb.shape[0] * idle_ma_per_led) / 1000.0


def limit_current(
    rgb: np.ndarray, max_current_a: float, ma_per_channel: float, idle_ma_per_led: float
) -> np.ndarray:
    """Scale a frame uniformly so its estimated current is at most max_current_a.

    rgb: (N, 3) uint8. Returns a new (N, 3) uint8 array; the input is unchanged.
    A frame already under the cap comes back equal. Scaling keeps hue: every
    channel is multiplied by the same factor and floored, so the result never
    exceeds the cap. If the idle current alone exceeds the cap, returns all zeros.
    """
    if estimate_current_a(rgb, ma_per_channel, idle_ma_per_led) <= max_current_a:
        return rgb.copy()
    budget_ma = max_current_a * 1000.0 - rgb.shape[0] * idle_ma_per_led
    if budget_ma <= 0.0:
        return np.zeros_like(rgb)
    channel_ma = float(np.sum(rgb, dtype=np.float64)) / 255.0 * ma_per_channel
    scale = budget_ma / channel_ma
    return np.floor(rgb.astype(np.float64) * scale).astype(np.uint8)
