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


def spectrum_smooth(levels, count: int) -> np.ndarray:
    """Music bars on a continuous frequency axis (the music and both modes).

    levels: (B,) floats 0..1 (clipped), lowest band first, LED 0 first. Band b's
    level sits at LED (b + 0.5) * count / B - 0.5, the centre of its segment in
    `spectrum`; each LED takes the linear interpolation of its two nearest centres,
    and LEDs outside the first or last centre take that band's level. Hue runs
    continuously from 0 (red) at LED 0 to 0.75 (violet) at the last LED; saturation
    1; value the interpolated level. B = 0 gives all dark.
    """
    lv = np.clip(np.asarray(levels, dtype=float), 0.0, 1.0)
    bands = lv.shape[0]
    if bands == 0 or count == 0:
        return np.zeros((count, 3), np.uint8)
    x = np.arange(count, dtype=float)
    centres = (np.arange(bands) + 0.5) * count / bands - 0.5
    value = np.interp(x, centres, lv)
    hue = x / max(count - 1, 1) * 0.75
    return hsv_to_rgb(hue, 1.0, value)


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


# --- Hue wash (M12) -------------------------------------------------------------------


def hue_wash(
    count: int,
    centroid_hz: float,
    level: float,
    t_since_onset: float,
    fmin: float = 80.0,
    fmax: float = 4000.0,
    ripple_speed_leds_s: float = 150.0,
    ripple_width: float = 12.0,
) -> np.ndarray:
    """Music mode where frequency sets the colour: low sounds red, high sounds violet.

    hue = 0.75 * clip(ln(centroid_hz / fmin) / ln(fmax / fmin), 0, 1); a centroid
    <= 0 (silence) gives hue 0. base value v = clip(level, 0, 1), saturation 1.
    Every LED has that hue. While 0 <= t_since_onset < 1 s a ripple pair travels
    out from the strip's centre c = (count - 1) / 2: with r = ripple_speed_leds_s
    * t_since_onset, a = 1 - t_since_onset and g(x) = exp(-x^2 / (2 ripple_width^2)),
    LED i has value min(1, v + a * (g(i - (c + r)) + g(i - (c - r)))). Outside that
    window the value is v alone. Invariants: the result is symmetric about c (to
    +-1 per channel, rounding), hue never leaves 0..0.75, and equal inputs give
    equal bytes. Returns a new (count, 3) uint8 array (use leds.hsv_to_rgb).
    """
    raise NotImplementedError("M12: hue_wash")


# --- HAL sequence (M13) ---------------------------------------------------------------
# One place for the timeline, in seconds since the trigger. The PC audio
# (pc/render_hal_audio.py FLASH_START_S) must equal HAL_DARK_S.

HAL_DARK_S = 5.0  # all dark; covers the ~4.5 s spoken line, which starts on the same event
HAL_FLASH_COUNT = 3  # full-strip red flashes
HAL_FLASH_ON_S = 0.5
HAL_FLASH_OFF_S = 0.5
HAL_FLASH_COLOR = (255, 0, 0)
HAL_EYE_START_S = HAL_DARK_S + HAL_FLASH_COUNT * (HAL_FLASH_ON_S + HAL_FLASH_OFF_S)  # 8.0
HAL_EYE_DURATION_S = 30.0
HAL_TOTAL_S = HAL_EYE_START_S + HAL_EYE_DURATION_S  # 38.0: hal_frame is None from here
HAL_EYE_PERIOD_S = 8.0  # one sweep to the far end and back
HAL_BLINK_EVERY_S = 3.0
HAL_BLINK_S = 0.15  # time the eye is shut in each blink


def red_eye(
    count: int, center: float, width: float = 10.0, core: float = 3.0, blink: float = 1.0
) -> np.ndarray:
    """A red eye: a glow with a hot core, centred on LED position `center` (float).

    With d = i - center: glow g = exp(-d^2 / (2 width^2)) in red (255, 0, 0); core
    c = exp(-d^2 / (2 (core / 2)^2)) in orange-white (255, 170, 90). LED i is
    (glow_colour * g * (1 - c) + core_colour * c) * clip(blink, 0, 1), rounded to
    uint8. So at the centre red > green > blue, red is 255 at blink 1 and every
    channel is 0 at blink 0. Works for a centre outside 0..count-1 (the glow
    just clips). Returns a new (count, 3) uint8 array.
    """
    d = np.arange(count, dtype=np.float64) - center
    g = np.exp(-(d**2) / (2 * width**2))
    c = np.exp(-(d**2) / (2 * (core / 2) ** 2))
    glow = np.array([255.0, 0.0, 0.0])
    hot = np.array([255.0, 170.0, 90.0])
    rgb = (glow * (g * (1 - c))[:, None] + hot * c[:, None]) * float(np.clip(blink, 0.0, 1.0))
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def hal_eye(count: int, u: float) -> np.ndarray:
    """The eye phase alone, u = seconds since the eye appeared (u >= 0; any u is valid).

    centre = (count - 1) / 2 * (1 + sin(2 pi u / HAL_EYE_PERIOD_S)), so the eye
    starts mid-strip and never leaves 0..count-1. blink = 0 while
    (u mod HAL_BLINK_EVERY_S) >= HAL_BLINK_EVERY_S - HAL_BLINK_S, else 1 (so the
    eye is open at u = 0). Returns red_eye(count, centre, blink=blink).
    `app.render("hal")` with no trigger shows this at u = t.
    """
    centre = (count - 1) / 2 * (1 + np.sin(2 * np.pi * u / HAL_EYE_PERIOD_S))
    shut = (u % HAL_BLINK_EVERY_S) >= HAL_BLINK_EVERY_S - HAL_BLINK_S
    return red_eye(count, float(centre), blink=0.0 if shut else 1.0)


def hal_frame(count: int, t: float) -> np.ndarray | None:
    """The whole HAL gag as a pure function of t, seconds since the trigger.

    t < 0 or t < HAL_DARK_S: all zeros. Then HAL_FLASH_COUNT flashes: for
    HAL_DARK_S <= t < HAL_EYE_START_S, with k = (t - HAL_DARK_S) mod
    (HAL_FLASH_ON_S + HAL_FLASH_OFF_S), the strip is solid HAL_FLASH_COLOR when
    k < HAL_FLASH_ON_S, else zeros. Then hal_eye(count, t - HAL_EYE_START_S) for
    HAL_EYE_START_S <= t < HAL_TOTAL_S. From HAL_TOTAL_S on: None (the sequence is
    over; the app restores the previous mode).
    """
    if t >= HAL_TOTAL_S:
        return None
    if t >= HAL_EYE_START_S:
        return hal_eye(count, t - HAL_EYE_START_S)
    if t >= HAL_DARK_S:
        k = (t - HAL_DARK_S) % (HAL_FLASH_ON_S + HAL_FLASH_OFF_S)
        if k < HAL_FLASH_ON_S:
            return solid(count, HAL_FLASH_COLOR)
    return np.zeros((count, 3), np.uint8)
