"""Synthetic array signals for tests and the hardware-free demo. Implemented in the frame (M0).

A far-field source at array-frame bearing theta (degrees, -90..90, positive toward
the +mic_x end) reaches mic m with delay tau_m = -mic_x[m] * sin(theta) / c
relative to the array centre: mics at larger x hear it first.
"""

from __future__ import annotations

import numpy as np

C_SOUND = 343.0  # m/s at about 20 C


def delays(mic_x, theta_deg: float, c: float = C_SOUND) -> np.ndarray:
    """(M,) arrival delay of each mic relative to the array centre, seconds."""
    return -np.asarray(mic_x, float) * np.sin(np.radians(theta_deg)) / c


def simulate_array(signal: np.ndarray, mic_x, theta_deg: float, rate: int) -> np.ndarray:
    """Delay a mono signal to each mic. Returns (n, M) float.

    Fractional delays are applied as linear phase in the frequency domain, so
    the delay is circular: pad the signal if its ends matter.
    """
    n = len(signal)
    spec = np.fft.rfft(signal)
    f = np.fft.rfftfreq(n, 1.0 / rate)
    tau = delays(mic_x, theta_deg)
    return np.stack([np.fft.irfft(spec * np.exp(-2j * np.pi * f * t), n) for t in tau], axis=1)


def bearing_from(array_xy, facing_deg: float, source_xy) -> float:
    """Array-frame bearing (degrees) of a room point, inverse of locate.world_bearing.

    Uses the convention in config.ArrayConfig: +mic_x points to facing_deg - 90,
    so world = facing - theta and theta = facing - world, wrapped to (-180, 180].
    """
    dx, dy = np.subtract(source_xy, array_xy)
    world = np.degrees(np.arctan2(dy, dx))
    return float(180.0 - (180.0 - (facing_deg - world)) % 360.0)  # (-180, 180], not [-180, 180)


def band_noise(n: int, rate: int, lo: float, hi: float, seed: int = 0) -> np.ndarray:
    """Unit-RMS noise band-limited to [lo, hi] Hz."""
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / rate)
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n)
    return x / np.sqrt(np.mean(x**2))
