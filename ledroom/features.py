"""Music and voice features from one mono frame. Stubs for M3.

All functions take float samples in full-scale units ([-1, 1)). dB values are
dBFS: 20 log10(rms), floored at FLOOR_DB.
"""

from __future__ import annotations

import numpy as np

FLOOR_DB = -120.0


def rms_dbfs(x: np.ndarray) -> float:
    """RMS level of all samples in dBFS, floored at FLOOR_DB. A full-scale sine is about -3.01."""
    raise NotImplementedError("M3: rms_dbfs")


def band_levels(x: np.ndarray, rate: int, edges_hz) -> np.ndarray:
    """Level of each band in dB, floored at FLOOR_DB.

    x: (n,) mono. Hann-window, rfft, sum |X|^2 over bins with edges[b] <= f <
    edges[b+1]. Returns (len(edges) - 1,). Only differences between bands and
    over time matter downstream, so any fixed scale is fine, but it must be the
    same for every call with the same n.
    """
    raise NotImplementedError("M3: band_levels")


class Agc:
    """Per-band automatic gain: maps dB levels to 0..1 against a decaying peak.

    peak[b] = max(level[b], peak[b] - decay_db_per_s * dt); output =
    clip((level - (peak - range_db)) / range_db, 0, 1). So a band at its recent
    peak shows 1 and one range_db below shows 0. Peaks start at -inf (the first
    update sets them).
    """

    def __init__(self, bands: int, decay_db_per_s: float = 6.0, range_db: float = 30.0):
        raise NotImplementedError("M3: Agc.__init__")

    def update(self, levels_db: np.ndarray, dt: float) -> np.ndarray:
        raise NotImplementedError("M3: Agc.update")


class OnsetDetector:
    """Spectral-flux onset detector for beats and claps.

    flux = sum over bins of max(0, |X_t| - |X_{t-1}|) (Hann-windowed rfft
    magnitudes). An onset fires when flux > threshold * median(recent flux,
    `history` frames), flux > min_flux, and at least refractory_s has passed
    since the last onset. strength = clip(flux / (threshold * median) - 1, 0, 1)
    when it fires, else 0. The first frame never fires.
    """

    def __init__(
        self,
        rate: int,
        threshold: float = 2.0,
        history: int = 43,
        min_flux: float = 1e-3,
        refractory_s: float = 0.1,
    ):
        raise NotImplementedError("M3: OnsetDetector.__init__")

    def update(self, x: np.ndarray, t: float) -> tuple[float, bool]:
        """Feed one frame (n,) taken at time t (seconds). Returns (strength, fired)."""
        raise NotImplementedError("M3: OnsetDetector.update")


class NoiseFloor:
    """Slow estimate of the background level: drops to a quieter frame at once,
    rises at most rise_db_per_s. Starts at the first value given."""

    def __init__(self, rise_db_per_s: float = 1.0):
        raise NotImplementedError("M3: NoiseFloor.__init__")

    def update(self, level_db: float, dt: float) -> float:
        raise NotImplementedError("M3: NoiseFloor.update")


def is_voice(x: np.ndarray, rate: int, floor_db: float, margin_db: float = 10.0) -> bool:
    """Crude voice activity: level at least margin_db above floor_db AND at least
    60% of the frame's power between 300 and 3400 Hz."""
    raise NotImplementedError("M3: is_voice")
