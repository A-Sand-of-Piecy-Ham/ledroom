"""Tonal peak tracker: steady narrow spectral lines, from the raw audio block.

A chord or a voice is a set of lines in the spectrum; a clap or noise is not.
PeakDetector.update(block, dt) returns the active tracks. A candidate is a local
maximum of the Hann magnitude spectrum (dB) in F_LO..F_HI that stands
PROMINENCE_DB above (a) a per-bin background and (b) the median of the spectrum
within about +-1/6 octave. It becomes a track once it is matched in two
consecutive blocks; that step is the track's "born" step. A track survives
MAX_MISS blocks without a match, so a held note is one track, and a note that
stops and is struck again is a new one.

Units: the spectrum is in dB relative to a full-scale sine (0 dB).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

F_LO, F_HI = 80.0, 4000.0  # Hz searched for peaks; also the ends of the strip mapping
PROMINENCE_DB = 12.0  # height above background and above the local median
LOCAL_OCTAVES = 1.0 / 6.0  # half-width of the local-level window
# The local level is the lower quartile, not the median: in a chord or a harmonic series the
# Hann lobes fill over half of the window and push the median up to the peaks' own height.
# For noise (exponential power) the quartile sits 3.8 dB under the median, so the threshold
# gets that much more: the same false-peak rate as 12 dB over the median.
LOCAL_PERCENTILE = 25.0
LOCAL_OFFSET_DB = 3.8
MIN_LOCAL_BINS = 8  # minimum half-width of that window, bins (~125 Hz): wider than two Hann lobes
EXCLUDE_BINS = 2  # a peak must be the maximum within this many bins (Hann main lobe is +-2)
MIN_DB = -70.0  # absolute floor: quieter lines are ignored
BG_SMOOTH_S = 0.3  # time constant of the power average the background follows
BG_RISE_DB_PER_S = 0.5  # the background rises at most this fast (a held note stays a peak)
START_BG_DB = 20.0  # the first block's background is its spectrum minus this
MATCH_BINS = 1.5  # a track matches a candidate within this many bins
MAX_MISS = 2  # blocks a track may go unmatched before it dies
LEVEL_RANGE_DB = 40.0  # level = dB above background / this, clipped to 0..1
MAX_TRACKS = 12


class Peak(NamedTuple):
    """One active track: frequency (Hz), level 0..1, and whether it was born this step."""

    freq_hz: float
    level: float
    born: bool


def log_position(freq_hz: float) -> float:
    """Position 0..1 of a frequency on a log scale from F_LO to F_HI (clipped)."""
    f = min(max(float(freq_hz), F_LO), F_HI)
    return float(np.log(f / F_LO) / np.log(F_HI / F_LO))


class _Track:
    __slots__ = ("bin", "freq", "level", "seen", "miss", "active", "born")

    def __init__(self, bin_: float, freq: float, level: float):
        self.bin, self.freq, self.level = bin_, freq, level
        self.seen = 1  # consecutive blocks matched
        self.miss = 0
        self.active = False
        self.born = False


class PeakDetector:
    """Stateful detector: one update() per app step, with the latest raw block."""

    def __init__(self, rate: int = 16000, block: int = 1024):
        self.rate = int(rate)
        self.block = int(block)
        self._df = self.rate / self.block
        self._window = np.hanning(self.block)
        self._scale = 2.0 / float(self._window.sum())  # full-scale sine -> magnitude 1
        self._freqs = np.fft.rfftfreq(self.block, d=1.0 / self.rate)
        self._lo = int(np.ceil(F_LO / self._df))
        self._hi = int(np.floor(F_HI / self._df))
        # Local-median half-width per bin, in bins.
        f = np.maximum(self._freqs, F_LO)
        half = np.round(f * (2.0**LOCAL_OCTAVES - 1.0) / self._df)
        self._half = np.maximum(half, MIN_LOCAL_BINS).astype(int)
        self._pow_avg: np.ndarray | None = None
        self._bg: np.ndarray | None = None
        self._tracks: list[_Track] = []

    def _spectrum_db(self, block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(block, dtype=np.float64)
        if x.shape[0] != self.block:  # use the newest samples, zero-pad if short
            x = np.pad(x[-self.block :], (max(self.block - x.shape[0], 0), 0))
        mag = np.abs(np.fft.rfft(x * self._window)) * self._scale
        power = mag * mag
        return 10.0 * np.log10(power + 1e-12), power

    def _candidates(self, db: np.ndarray) -> list[tuple[int, float, float]]:
        """(bin, refined freq Hz, dB above background) of qualifying local maxima."""
        bg = self._bg
        lo, hi = self._lo, self._hi
        out = []
        cand = np.flatnonzero(
            (db[lo : hi + 1] >= MIN_DB) & (db[lo : hi + 1] - bg[lo : hi + 1] >= PROMINENCE_DB)
        )
        for i in cand + lo:
            a, b = max(i - EXCLUDE_BINS, 0), min(i + EXCLUDE_BINS + 1, db.size)
            if db[i] < db[a:b].max() or (db[a:i] == db[i]).any():
                continue
            h = self._half[i]
            local = np.percentile(db[max(i - h, 0) : min(i + h + 1, db.size)], LOCAL_PERCENTILE)
            if db[i] - local < PROMINENCE_DB + LOCAL_OFFSET_DB:
                continue
            # Parabolic interpolation of the log magnitude.
            y0, y1, y2 = db[i - 1], db[i], db[i + 1]
            den = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / den if den < -1e-9 else 0.0
            delta = min(max(delta, -0.5), 0.5)
            out.append((int(i), (i + delta) * self._df, float(db[i] - bg[i])))
        return out

    def update(self, block: np.ndarray, dt: float) -> list[Peak]:
        """Advance one step with the latest raw block; return active tracks, strongest first."""
        db, power = self._spectrum_db(block)
        if self._bg is None:
            self._pow_avg = power.copy()
            self._bg = db - START_BG_DB  # sound already playing at start is not "background"
        else:
            a = 1.0 - float(np.exp(-dt / BG_SMOOTH_S))
            self._pow_avg += a * (power - self._pow_avg)
            smooth = 10.0 * np.log10(self._pow_avg + 1e-12)
            self._bg = np.where(
                smooth < self._bg, smooth, np.minimum(smooth, self._bg + BG_RISE_DB_PER_S * dt)
            )
        cands = sorted(self._candidates(db), key=lambda c: -c[2])
        used: set[int] = set()
        for tr in self._tracks:
            tr.born = False
            best, best_d = None, MATCH_BINS
            for j, (_, freq, _) in enumerate(cands):
                d = abs(freq / self._df - tr.bin)
                if j not in used and d <= best_d:
                    best, best_d = j, d
            if best is None:
                tr.miss += 1
                tr.seen = 0 if not tr.active else tr.seen
                continue
            used.add(best)
            _, freq, above = cands[best]
            tr.bin, tr.freq, tr.level = (
                freq / self._df,
                freq,
                float(np.clip(above / LEVEL_RANGE_DB, 0, 1)),
            )
            tr.miss = 0
            tr.seen += 1
            if not tr.active and tr.seen >= 2:
                tr.active = tr.born = True
        for j, (_, freq, above) in enumerate(cands):
            if j not in used:
                level = float(np.clip(above / LEVEL_RANGE_DB, 0, 1))
                self._tracks.append(_Track(freq / self._df, freq, level))
        # A pending track dies on its first miss; an active one after MAX_MISS.
        self._tracks = [t for t in self._tracks if t.miss <= (MAX_MISS if t.active else 0)]
        act = sorted((t for t in self._tracks if t.active), key=lambda t: -t.level)[:MAX_TRACKS]
        return [Peak(t.freq, t.level, t.born) for t in act]
