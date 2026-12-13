"""NoiseGate's cross-band cap: an overtone shows at its own level, not at full scale."""

import numpy as np

from ledroom.config import AudioConfig
from ledroom.features import NoiseGate, band_levels


def _bars(overtone_db: float, cross_band_db: float) -> tuple[float, float]:
    """Bars of the 440 Hz and 880 Hz bands after 2 s of tone that starts from silence."""
    a = AudioConfig(band_edges_hz=[80, 200, 400, 800, 1600, 3200, 5600, 7900])
    edges = a.music_edges()
    gate = NoiseGate(len(edges) - 1, a.rate, edges, cross_band_db=cross_band_db)
    rng = np.random.default_rng(0)
    n = a.block
    for k in range(60):
        t = (np.arange(n) + k * n) / a.rate
        on = 0.3 if k >= 30 else 0.0
        x = on * (
            np.sin(2 * np.pi * 440 * t) + 10 ** (overtone_db / 20) * np.sin(2 * np.pi * 880 * t)
        )
        x = x + 1e-4 * rng.standard_normal(n)
        out = gate.update(x, band_levels(x, a.rate, edges), n / a.rate)
    b440 = int(np.searchsorted(edges, 440)) - 1
    b880 = int(np.searchsorted(edges, 880)) - 1
    return float(out[b440]), float(out[b880])


def test_uncapped_overtone_is_full_scale():
    # The behavior the cap fixes: per-band scaling stretches a -30 dB overtone to 1.
    assert _bars(-30, np.inf)[1] > 0.95


def test_capped_overtone_shows_its_level():
    note, over = _bars(-30, 12.0)
    assert note > 0.95
    assert 0.2 < over < 0.6  # (−30 + 12 + 30) / 30 = 0.4


def test_capped_far_overtone_is_dark():
    assert _bars(-45, 12.0)[1] < 0.05


def test_cap_leaves_near_equal_bands_bright():
    assert _bars(-6, 12.0)[1] > 0.95
