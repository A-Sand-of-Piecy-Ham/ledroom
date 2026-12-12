"""M12: hue mode (frequency sets the colour): spectral_centroid, hue_wash, the mode."""

import colorsys

import numpy as np
import pytest

from ledroom import effects, features
from ledroom.app import App, FileSource, render

RATE = 16000


def _sine(f, n=1024):
    return np.sin(2 * np.pi * f * np.arange(n) / RATE)


def _hue(rgb):
    r, g, b = (float(c) / 255.0 for c in rgb)
    return colorsys.rgb_to_hsv(r, g, b)[0]


# --- spectral_centroid ----------------------------------------------------------------


@pytest.mark.parametrize("f", [200.0, 1000.0, 3000.0])
def test_centroid_of_a_sine_is_its_frequency(f):
    assert features.spectral_centroid(_sine(f), RATE) == pytest.approx(f, rel=0.02)


def test_centroid_of_silence_is_zero():
    assert features.spectral_centroid(np.zeros(1024), RATE) == 0.0


def test_centroid_orders_low_and_high_sounds():
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(1024)
    lo, mid, hi = (features.spectral_centroid(x, RATE) for x in (_sine(200), noise, _sine(3000)))
    assert lo < mid < hi
    assert mid == pytest.approx(RATE / 4, rel=0.15)  # white noise: flat up to rate / 2


# --- hue_wash -------------------------------------------------------------------------


def test_hue_runs_red_to_violet_with_frequency():
    quiet = [
        effects.hue_wash(20, c, 1.0, 5.0) for c in (1, 80, 150, 300, 600, 1200, 2400, 4000, 9e3)
    ]
    assert all(r.shape == (20, 3) and r.dtype == np.uint8 for r in quiet)
    assert all(np.array_equal(r, np.tile(r[0], (20, 1))) for r in quiet)  # one colour, no ripple
    hues = [_hue(r[0]) for r in quiet]
    assert hues == sorted(hues)
    assert hues[0] == pytest.approx(0.0, abs=0.01) and hues[1] == pytest.approx(0.0, abs=0.01)
    assert hues[-1] == pytest.approx(0.75, abs=0.01) and hues[-2] == pytest.approx(0.75, abs=0.01)
    assert hues[3] == pytest.approx(0.75 * np.log(300 / 80) / np.log(50), abs=0.01)
    assert tuple(effects.hue_wash(5, 0.0, 1.0, 5.0)[0]) == (255, 0, 0)  # silence: red


def test_level_sets_the_brightness():
    assert not effects.hue_wash(10, 500.0, 0.0, 5.0).any()
    assert effects.hue_wash(10, 500.0, 0.5, 5.0).max() == pytest.approx(128, abs=1)
    assert np.array_equal(
        effects.hue_wash(10, 500.0, 7.0, 5.0), effects.hue_wash(10, 500.0, 1.0, 5.0)
    )


def test_ripple_travels_out_from_the_centre_and_fades():
    n = 101  # centre LED 50
    peaks = []
    for t in (0.1, 0.3, 0.9):
        v = effects.hue_wash(n, 1000.0, 0.0, t).max(axis=1).astype(int)
        peaks.append((int(np.argmax(v[51:])) + 51, int(v.max())))
    assert abs(peaks[0][0] - 65) <= 1  # r = 150 * 0.1
    assert abs(peaks[1][0] - 95) <= 1  # r = 150 * 0.3
    assert peaks[2][1] < peaks[0][1]  # a = 1 - t
    assert effects.hue_wash(n, 1000.0, 0.0, 1.0).max() == 0  # over after one second
    assert effects.hue_wash(n, 1000.0, 0.0, -0.5).max() == 0  # not yet


def test_ripple_adds_to_the_value_and_caps_at_full():
    out = effects.hue_wash(101, 1000.0, 0.3, 0.2)  # a = 0.8, ripple at 50 +- 30
    assert out[80].max() == 255 and out[20].max() == 255
    assert out[50].max() < 255


@pytest.mark.parametrize("t", [0.0, 0.2, 0.5, 0.8])
def test_ripple_is_symmetric_about_the_centre(t):
    out = effects.hue_wash(101, 800.0, 0.4, t).astype(int)
    assert np.abs(out[50 - np.arange(51)] - out[50 + np.arange(51)]).max() <= 1


# --- the mode -------------------------------------------------------------------------


def test_render_hue_is_hue_wash_of_the_mean_level():
    n = 60
    xy = np.stack([np.linspace(0, 5, n), np.zeros(n)], axis=1)
    levels = [0.2, 0.4, 0.6, 0.8, 0.0, 0.0, 0.8]  # mean 0.4
    out = render("hue", 1.0, levels, 0.9, None, xy, centroid_hz=1000.0, t_since_onset=0.25)
    assert np.array_equal(out, effects.hue_wash(n, 1000.0, 0.4, 0.25))


class _Clock:
    t = 0.0

    def __call__(self):
        return self.t


class _Sender:
    def __init__(self):
        self.frames = []

    def send(self, rgb):
        self.frames.append(rgb.copy())


def _hue_of_steps(cfg, f):
    clock, sender = _Clock(), _Sender()
    x = (0.3 * np.sin(2 * np.pi * f * np.arange(2 * RATE) / RATE)).astype(np.float32)
    srcs = {
        a.name: FileSource(np.tile(x[:, None], (1, len(a.mic_x))), cfg.audio.rate, clock)
        for a in cfg.arrays
    }
    app = App(cfg, srcs, sender)
    app.set_mode("hue")
    for t in (0.5, 0.525, 0.55, 0.575):
        clock.t = t
        app.step(t)
    return _hue(sender.frames[-1][0])


def test_step_in_hue_mode_colours_by_the_sound(cfg):
    low, high = _hue_of_steps(cfg, 150.0), _hue_of_steps(cfg, 3000.0)
    assert low < 0.2 and high > 0.55
