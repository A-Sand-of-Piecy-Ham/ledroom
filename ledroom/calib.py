"""Camera calibration of LED positions (M11).

The PS3 Eye watches the strip while its LEDs light one at a time. Each LED's
image position, found against a dark reference frame, gives a track through
the image. The track's sharpest turns are the strip's corners, which match the
interior points of `leds.path`. LEDs between two corners are spaced evenly in
the room, so slack or uneven hanging at one corner no longer shifts every LED
after it. The result, (count, 2) room metres, goes to a JSON map that App uses
in place of `leds.led_positions` when `leds.map` is set.

Only `run_calibration` touches hardware (the camera, the strip). It imports
cv2 at call time, like sounddevice in capture.py, so tests and the service run
without OpenCV. Everything else is plain numpy.
"""

from __future__ import annotations

import numpy as np


def led_centroid(on, off, min_contrast: float = 30.0, radius: int = 6):
    """Image position of the one lit LED, or None when it is not seen.

    on, off: (H, W) or (H, W, 3) frames, uint8 or float; colour frames are
    averaged over channels to grey. d = grey(on) - grey(off), negatives set to
    0. If d.max() < min_contrast, returns None. Otherwise returns (u, v) =
    (column, row) in pixels, floats: the d-weighted centroid of the pixels
    within `radius` pixels (Chebyshev distance) of the brightest pixel whose d
    is at least 0.5 * d.max(). A bright spot further away (a reflection, a
    second light) does not move the result.
    """
    raise NotImplementedError("M11: led_centroid")


def find_corners(uv, n_corners: int, smooth: int = 5) -> list[int]:
    """LED indices of the strip's corners, from its track through the image.

    uv: (N, 2) floats, a NaN row for each LED not seen. Missing rows are filled
    by linear interpolation over the LED index (before the first or after the
    last seen LED: the nearest seen one). Fewer than 2 seen rows: ValueError.
    The filled track p is smoothed by a centred moving average of `smooth`
    samples (the window shrinks at the ends). The turning angle at i, for
    smooth <= i < N - smooth, is the angle in radians between p[i] -
    p[i - smooth] and p[i + smooth] - p[i] (0 where either is zero length).
    Returns up to n_corners indices, ascending: taken greedily by largest
    turning angle, skipping any within 2 * smooth of one already taken.
    n_corners == 0 returns [].
    """
    raise NotImplementedError("M11: find_corners")


def positions_from_corners(path, count: int, corners) -> np.ndarray:
    """Room (x, y) of every LED, given which LED sits at each interior path point.

    path: K >= 2 points (x, y) in metres. corners: K - 2 LED indices matching
    path[1:-1]. LED 0 is at path[0], LED count - 1 at path[-1], and LED
    corners[k] at path[k + 1]; the LEDs between two such anchors are evenly
    spaced on the straight segment joining them. Returns (count, 2) floats.
    ValueError if len(corners) != K - 2, or the corners are not strictly
    increasing and strictly inside (0, count - 1).
    """
    raise NotImplementedError("M11: positions_from_corners")


def save_map(path, led_xy, uv=None) -> None:
    """Write an LED map: JSON {"count": N, "led_xy": [[x, y], ...]} and, when
    uv is given, "uv": [[u, v] or null, ...] (image positions, null for an LED
    not seen; kept for inspection only)."""
    raise NotImplementedError("M11: save_map")


def load_map(path, count: int) -> np.ndarray:
    """Read an LED map written by save_map. Returns led_xy as (count, 2) floats.
    ValueError if the file's count is not `count`. OSError if it is missing."""
    raise NotImplementedError("M11: load_map")


def run_calibration(
    cfg,
    device: str = "/dev/video9",
    out: str = "config/led_map.json",
    level: int = 80,
    settle_s: float = 0.12,
) -> int:
    """`ledroom calibrate`: light each LED in turn, find it in the camera, write the map.

    Hardware; never called by tests (checked by the owner at Checkpoint C).
    1. Fix the camera: `v4l2-ctl -d DEVICE` with auto_exposure=1 (manual),
       gain_automatic=0, white_balance_automatic=0, and a low exposure and
       gain so a lit LED is a small spot, not a bloom. Open it with cv2.
    2. Through a DdpSender to cfg.leds.host: all LEDs off; the off frame is
       the per-pixel median of 3 grabs.
    3. For each LED i: send only LED i at (level, level, level), wait
       settle_s, discard the frames the camera buffered meanwhile, grab one,
       led_centroid(on, off). Print progress every 50 LEDs.
    4. Print how many LEDs were seen. If fewer than half: print why that may
       be (camera placement, exposure) and return 1 without writing a map.
    5. find_corners(uv, len(cfg.leds.path) - 2), positions_from_corners, then
       save_map(out, led_xy, uv). Also write out with suffix .png: the off
       frame with each seen LED's index drawn every 10 LEDs and each corner
       circled, for the owner to check. Print the corner indices.
    Leaves the strip dark and the camera released, also on error or Ctrl-C.
    Returns 0 on success.
    """
    raise NotImplementedError("M11: run_calibration")
