"""Direction of arrival for a linear array with SRP-PHAT.

Convention (shared with sim.py and locate.py): theta in degrees, -90..90, positive
toward the +mic_x end of the array; 0 is broadside. A linear array cannot tell
front from back, which is why arrays are mounted against walls.
"""

from __future__ import annotations

import functools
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
    n, m = frames.shape
    thetas = np.asarray(thetas_deg, dtype=float)
    window, band, pairs, steer = _srp_tables(
        n, rate, tuple(float(x) for x in mic_x), thetas.tobytes(), fmin, fmax, c
    )
    spec = np.fft.rfft(frames * window[:, None], axis=0)[band]  # (bins, M)
    i, j = pairs
    cross = spec[:, i] * np.conj(spec[:, j])  # (bins, P)
    r = cross / (np.abs(cross) + 1e-12)
    # sum over pairs p and bins b of Re(r[b, p] * steer[p, b, k])
    return np.real(np.einsum("bp,pbk->k", r, steer))


@functools.lru_cache(maxsize=16)
def _srp_tables(n, rate, mic_x, thetas_bytes, fmin, fmax, c):
    """Everything in srp_phat that depends only on the geometry and grid, built
    once per (window length, rate, array, grid, band): the Hann window, the band
    mask, the mic pairs i < j, and steer[p, b, k] = exp(-2j pi f_b (x_i - x_j)
    sin(theta_k) / c). Rebuilding steer on every call was ~90% of the cost
    (26 ms per bearing on the Pi 5, 2026-12-12)."""
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        raise ValueError("no rfft bins between fmin and fmax")
    f = freqs[band]
    x = np.asarray(mic_x)
    i, j = np.triu_indices(len(x), k=1)
    sin_t = np.sin(np.radians(np.frombuffer(thetas_bytes)))
    delay = (x[i] - x[j])[:, None, None] * f[None, :, None] * sin_t[None, None, :]
    steer = np.exp(-2j * np.pi * delay / c)
    steer.setflags(write=False)
    return np.hanning(n), band, (i, j), steer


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


def unsquash(theta_deg: float, scale: float) -> float:
    """Undo a measured bearing compression: arcsin(sin(theta) / scale), in degrees.

    A small array (the PS3 Eye spans 6 cm) reports angles pulled toward broadside;
    scripts/doa-trial measured sin(reported) ~= scale * sin(true), scale 0.34 for the
    Eye (2026-12-13). The ratio is clipped to [-1, 1], so readings past arcsin(scale)
    come out as +-90. scale 1.0 returns theta unchanged.
    """
    if scale == 1.0:
        return theta_deg
    r = np.clip(np.sin(np.radians(theta_deg)) / scale, -1.0, 1.0)
    return float(np.degrees(np.arcsin(r)))
