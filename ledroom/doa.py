"""Direction of arrival for a linear array with SRP-PHAT. Stubs for M4.

Convention (shared with sim.py and locate.py): theta in degrees, -90..90, positive
toward the +mic_x end of the array; 0 is broadside. A linear array cannot tell
front from back, which is why arrays are mounted against walls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sim import C_SOUND


@dataclass(frozen=True)
class Bearing:
    """One DoA estimate.

    theta_deg: grid bearing with the highest SRP power.
    sharpness: the map's maximum divided by its largest possible value,
        P_max / (pairs * bins), with pairs = M (M - 1) / 2 and bins the number of
        rfft bins in [fmin, fmax]. In [0, 1]: near 1 when every pair agrees on one
        direction (a source well above the noise), about 0.02 (never above ~0.06
        in measurement) for independent noise. Used as confidence. (T2 frame build:
        replaces (max - mean) / std, which cannot tell a source from noise on a
        smooth SRP map; measured 1.2-3.0 for sources and 1.5-2.6 for noise.)
    power: the map's maximum (relative units; compare only within one array).
    """

    theta_deg: float
    sharpness: float
    power: float


def theta_grid(step_deg: float) -> np.ndarray:
    """Bearings -90..90 inclusive at step_deg spacing (both ends included)."""
    n = int(round(180.0 / step_deg)) + 1
    return -90.0 + step_deg * np.arange(n)


def srp_phat(
    frames: np.ndarray,
    mic_x,
    rate: int,
    thetas_deg: np.ndarray,
    fmin: float = 300.0,
    fmax: float = 4000.0,
    c: float = C_SOUND,
) -> np.ndarray:
    """Steered response power with phase transform.

    frames: (n, M) one window per channel. X_m = rfft(hann * frames[:, m]).
    For each mic pair i < j: R_ij = X_i conj(X_j) / (|X_i conj(X_j)| + eps).
    P(theta) = sum over pairs, over bins with fmin <= f <= fmax, of
        Re(R_ij(f) * exp(-2j pi f (x_i - x_j) sin(theta) / c)).
    Returns (K,) for K = len(thetas_deg). The peak is at the source bearing in
    the convention above (a source at theta delays mic m by -x_m sin(theta)/c).
    """
    frames = np.asarray(frames, dtype=float)
    mic_x = np.asarray(mic_x, dtype=float)
    thetas = np.asarray(thetas_deg, dtype=float)
    n, m = frames.shape
    spec = np.fft.rfft(frames * np.hanning(n)[:, None], axis=0)  # (bins, M)
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        raise ValueError("no rfft bins between fmin and fmax")
    spec, f = spec[band], freqs[band]
    sin_t = np.sin(np.radians(thetas))  # (K,)
    power = np.zeros(len(thetas))
    for i in range(m - 1):
        for j in range(i + 1, m):
            cross = spec[:, i] * np.conj(spec[:, j])
            r = cross / (np.abs(cross) + 1e-12)  # (bins,)
            # exp(-2j pi f (x_i - x_j) sin(theta) / c), shape (bins, K)
            steer = np.exp(-2j * np.pi * np.outer(f, sin_t) * (mic_x[i] - mic_x[j]) / c)
            power += np.real(r @ steer)
    return power


def estimate_bearing(
    frames: np.ndarray,
    mic_x,
    rate: int,
    step_deg: float = 1.0,
    fmin: float = 300.0,
    fmax: float = 4000.0,
) -> Bearing:
    """srp_phat over theta_grid(step_deg), reduced to a Bearing (see Bearing for sharpness)."""
    frames = np.asarray(frames, dtype=float)
    grid = theta_grid(step_deg)
    p = srp_phat(frames, mic_x, rate, grid, fmin, fmax)
    k = int(np.argmax(p))
    m = frames.shape[1]
    freqs = np.fft.rfftfreq(frames.shape[0], 1.0 / rate)
    bins = int(np.count_nonzero((freqs >= fmin) & (freqs <= fmax)))
    pmax = float(p[k])
    sharp = min(max(pmax / (m * (m - 1) / 2 * bins), 0.0), 1.0)
    return Bearing(theta_deg=float(grid[k]), sharpness=sharp, power=pmax)
