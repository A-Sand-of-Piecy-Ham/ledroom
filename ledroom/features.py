"""Music and voice features from one mono frame. Stubs for M3.

All functions take float samples in full-scale units ([-1, 1)). dB values are
dBFS: 20 log10(rms), floored at FLOOR_DB.
"""

from __future__ import annotations

from collections import deque

import numpy as np

FLOOR_DB = -120.0


def rms_dbfs(x: np.ndarray) -> float:
    """RMS level of all samples in dBFS, floored at FLOOR_DB. A full-scale sine is about -3.01."""
    x = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    if rms < 10 ** (FLOOR_DB / 20):
        return FLOOR_DB
    return 20.0 * float(np.log10(rms))


def band_levels(x: np.ndarray, rate: int, edges_hz) -> np.ndarray:
    """Level of each band in dB, floored at FLOOR_DB.

    x: (n,) mono. Hann-window, rfft, sum |X|^2 over bins with edges[b] <= f <
    edges[b+1]. Returns (len(edges) - 1,). Only differences between bands and
    over time matter downstream, so any fixed scale is fine, but it must be the
    same for every call with the same n.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    power = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / rate)
    edges = np.asarray(edges_hz, dtype=float)
    floor_power = 10 ** (FLOOR_DB / 10)
    out = np.full(edges.shape[0] - 1, FLOOR_DB)
    for b in range(edges.shape[0] - 1):
        e = float(power[(freqs >= edges[b]) & (freqs < edges[b + 1])].sum())
        if e > floor_power:
            out[b] = 10.0 * np.log10(e)
    return out


def spectral_centroid(frame: np.ndarray, rate: int) -> float:
    """Magnitude-weighted mean frequency of one mono frame, in Hz (the "brightness" of a sound).

    m = |rfft(frame * hann)|; centroid = sum(f * m) / sum(m) over the rfft bins.
    Returns 0.0 when sum(m) < 1e-9 (silence). A steady sine at f gives about f
    (within 2% for f well inside 0..rate/2 and a frame of 512 samples or more).
    """
    raise NotImplementedError("M12: spectral_centroid")


class Agc:
    """Per-band automatic gain: maps dB levels to 0..1 against a decaying peak.

    peak[b] = max(level[b], peak[b] - decay_db_per_s * dt); output =
    clip((level - (peak - range_db)) / range_db, 0, 1). So a band at its recent
    peak shows 1 and one range_db below shows 0. Peaks start at -inf (the first
    update sets them).
    """

    def __init__(self, bands: int, decay_db_per_s: float = 6.0, range_db: float = 30.0):
        self._decay = decay_db_per_s
        self._range = range_db
        self._peak = np.full(bands, -np.inf)

    def update(self, levels_db: np.ndarray, dt: float) -> np.ndarray:
        level = np.asarray(levels_db, dtype=float)
        self._peak = np.maximum(level, self._peak - self._decay * dt)
        return np.clip((level - (self._peak - self._range)) / self._range, 0.0, 1.0)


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
        self._rate = rate
        self._threshold = threshold
        self._min_flux = min_flux
        self._refractory_s = refractory_s
        self._prev: np.ndarray | None = None
        self._fluxes: deque[float] = deque(maxlen=history)
        self._last_onset = -np.inf

    def update(self, x: np.ndarray, t: float) -> tuple[float, bool]:
        """Feed one frame (n,) taken at time t (seconds). Returns (strength, fired)."""
        x = np.asarray(x, dtype=np.float64)
        mag = np.abs(np.fft.rfft(x * np.hanning(x.shape[0])))
        if self._prev is None:
            self._prev = mag
            return 0.0, False
        flux = float(np.maximum(mag - self._prev, 0.0).sum())
        self._prev = mag
        strength, fired = 0.0, False
        if self._fluxes:
            base = self._threshold * float(np.median(self._fluxes))
            if flux > base and flux > self._min_flux and t - self._last_onset >= self._refractory_s:
                fired = True
                self._last_onset = t
                strength = min(1.0, flux / base - 1.0) if base > 0.0 else 1.0
        self._fluxes.append(flux)
        return strength, fired


class NoiseFloor:
    """Slow estimate of the background level: drops to a quieter frame at once,
    rises at most rise_db_per_s. Starts at the first value given."""

    def __init__(self, rise_db_per_s: float = 1.0):
        self._rise = rise_db_per_s
        self._value: float | None = None

    def update(self, level_db: float, dt: float) -> float:
        if self._value is None or level_db < self._value:
            self._value = float(level_db)
        else:
            self._value = min(float(level_db), self._value + self._rise * dt)
        return self._value


def spectral_flatness(x: np.ndarray, rate: int, lo_hz: float, hi_hz: float) -> float:
    """Geometric over arithmetic mean of the Hann power spectrum between lo_hz and hi_hz.

    About 0.56 for white noise (a single periodogram, not 1.0), about 0.3 for pink
    noise, near 0 for tones and chords. Silence (no power) returns 0.0.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    power = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / rate)
    p = power[(freqs >= lo_hz) & (freqs < hi_hz)]
    mean = float(p.mean()) if p.size else 0.0
    if mean < 1e-20:
        return 0.0
    return float(np.exp(np.mean(np.log(p + 1e-20))) / mean)


class NoiseGate:
    """Keeps room noise off the music bars. Sits between band_levels and the bars.

    Per band it tracks a background (drops at once to a quieter level, rises at most
    bg_rise_db_per_s) and outputs 0 for a band under margin_db above it. The
    normalisation peak decays like Agc's but never sinks below background + min_span_db,
    so steady noise cannot be stretched to full scale. Spectral flatness of the block
    scales every bar toward 0: gain 1 up to flat_threshold, 0 at flat_threshold +
    flat_ramp (white noise measures 0.51 to 0.63 on 1024 samples, music-like signals
    under 0.1). Output is smoothed per bar with attack_s and release_s (one-pole).
    """

    def __init__(
        self,
        bands: int,
        rate: int,
        edges_hz,
        margin_db: float = 6.0,
        min_span_db: float = 20.0,
        bg_rise_db_per_s: float = 1.0,
        flat_threshold: float = 0.4,
        flat_ramp: float = 0.1,
        attack_s: float = 0.03,
        release_s: float = 0.15,
        bg_smooth_s: float = 0.5,
        decay_db_per_s: float = 6.0,
        range_db: float = 30.0,
        cross_band_db: float = np.inf,
    ):
        self._rate = rate
        self._cross = cross_band_db
        self._lo, self._hi = float(edges_hz[0]), float(edges_hz[-1])
        self._margin = margin_db
        self._span = min_span_db
        self._rise = bg_rise_db_per_s
        self._thr = flat_threshold
        self._ramp = max(flat_ramp, 1e-9)
        self._attack = attack_s
        self._release = release_s
        self._decay = decay_db_per_s
        self._range = range_db
        self._bg_tau = max(bg_smooth_s, 1e-9)
        self._bg: np.ndarray | None = None
        self._smooth: np.ndarray | None = None
        self._peak = np.full(bands, -np.inf)
        self._out = np.zeros(bands)
        self.flatness = 0.0

    def update(self, block: np.ndarray, levels_db: np.ndarray, dt: float) -> np.ndarray:
        """block: the mono samples levels_db came from. Returns bars in 0..1."""
        level = np.asarray(levels_db, dtype=float)
        # The background follows a smoothed level: a narrow band of random noise
        # swings several dB block to block, and its minimum would sit far below
        # its typical level.
        if self._bg is None or self._smooth is None:
            self._smooth = level.copy()
            self._bg = level.copy()
        else:
            self._smooth = self._smooth + (1.0 - np.exp(-dt / self._bg_tau)) * (
                level - self._smooth
            )
            self._bg = np.where(
                self._smooth < self._bg,
                self._smooth,
                np.minimum(self._smooth, self._bg + self._rise * dt),
            )
        self._peak = np.maximum(level, self._peak - self._decay * dt)
        peak = np.maximum(self._peak, self._bg + self._span)
        # A band's reference may not sink more than cross_band_db below the loudest
        # band's: without this an overtone 30 dB under its note lit at full scale,
        # so every note also lit the octaves above it.
        peak = np.maximum(peak, float(self._peak.max()) - self._cross)
        target = np.clip((level - (peak - self._range)) / self._range, 0.0, 1.0)
        target = np.where(level < self._bg + self._margin, 0.0, target)
        self.flatness = spectral_flatness(block, self._rate, self._lo, self._hi)
        target = target * float(
            np.clip((self._thr + self._ramp - self.flatness) / self._ramp, 0, 1)
        )
        tau = np.where(target > self._out, self._attack, self._release)
        alpha = 1.0 - np.exp(-dt / np.maximum(tau, 1e-9))
        self._out = self._out + alpha * (target - self._out)
        return self._out.copy()

    def onset_ok(self, block_db: float, floor_db: float) -> bool:
        """False while the block is within margin_db of the overall floor.

        Flatness is not used: snares, hi-hats and claps are broadband.
        """
        return block_db >= floor_db + self._margin


def is_voice(x: np.ndarray, rate: int, floor_db: float, margin_db: float = 10.0) -> bool:
    """Crude voice activity: level at least margin_db above floor_db AND at least
    60% of the frame's power between 300 and 3400 Hz."""
    x = np.asarray(x, dtype=np.float64)
    if rms_dbfs(x) < floor_db + margin_db:
        return False
    n = x.shape[0]
    power = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / rate)
    total = float(power.sum())
    if total <= 0.0:
        return False
    in_band = float(power[(freqs >= 300.0) & (freqs <= 3400.0)].sum())
    return in_band / total >= 0.6
