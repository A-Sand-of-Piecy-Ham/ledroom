"""Music bars on a continuous frequency axis, and the clap-only flash (owner 2026-12-13)."""

import numpy as np

from ledroom import effects, leds
from ledroom.config import AudioConfig


def test_music_edges_are_mel_spaced_with_exact_ends():
    a = AudioConfig(band_edges_hz=(80.0, 7900.0), music_bands=40)
    e = np.array(a.music_edges())
    assert e.shape == (41,) and e[0] == 80.0 and e[-1] == 7900.0
    assert (np.diff(e) > 0).all()
    mel = 2595 * np.log10(1 + e / 700)
    assert np.allclose(np.diff(mel), np.diff(mel)[0])
    # Every band spans at least two FFT bins at 1024 samples, 16 kHz (15.6 Hz bins).
    assert np.diff(e).min() >= 2 * 16000 / 1024


def test_music_bands_zero_keeps_the_given_edges():
    a = AudioConfig(band_edges_hz=(100.0, 200.0, 400.0), music_bands=0)
    assert a.music_edges() == (100.0, 200.0, 400.0)


def test_spectrum_smooth_interpolates_between_band_centres():
    out = effects.spectrum_smooth([0.0, 1.0], 4)  # centres at LEDs 0.5 and 2.5
    v = out.max(axis=1)
    assert v[0] == 0 and v[3] == 255  # outside the centres: the end band's level
    assert v[1] in (63, 64) and v[2] in (191, 192)  # a quarter and three quarters


def test_spectrum_smooth_hue_runs_red_to_violet():
    out = effects.spectrum_smooth(np.ones(5), 100)
    assert out.shape == (100, 3) and out.dtype == np.uint8
    assert tuple(out[0]) == (255, 0, 0)
    assert tuple(out[-1]) == tuple(leds.hsv_to_rgb(0.75, 1, 1)[0])
    assert len({tuple(p) for p in out}) > 50  # no flat segments


def test_spectrum_smooth_empty_is_dark():
    assert not effects.spectrum_smooth([], 10).any()
