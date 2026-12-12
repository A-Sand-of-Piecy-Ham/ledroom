"""Wave and bloom modes: Schroedinger field invariants (owner-requested, 2026-12-12)."""

import time

import numpy as np
import pytest

from ledroom import wave

FIELDS = (wave.WaveField, wave.BloomField)
QUIET = np.full(7, 0.05)


def _hit(*bands: int, level: float = 0.9) -> np.ndarray:
    lv = QUIET.copy()
    lv[list(bands)] = level
    return lv


def _width(p: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """(centroid, std) of the density p over positions x."""
    c = float((p * x).sum() / p.sum())
    return c, float(np.sqrt((p * (x - c) ** 2).sum() / p.sum()))


@pytest.mark.parametrize("cls", FIELDS)
def test_no_nan_after_random_driving(cls):
    rng = np.random.default_rng(1)
    f = cls(300, seed=2)
    for _ in range(1000):
        f.step(0.025, rng.random(7))
    assert np.isfinite(f.psi).all()
    out = f.render()
    assert out.shape == (300, 3) and out.dtype == np.uint8


def test_norm_non_increasing_without_injection():
    f = wave.WaveField(300, seed=3, g=0.0)
    f.inject(0.5, 1.0, wave.K0)
    norms = []
    for _ in range(200):
        f.step(0.025, np.zeros(7))
        norms.append(f.norm())
    assert all(b <= a + 1e-12 for a, b in zip(norms, norms[1:], strict=False))
    assert norms[-1] < norms[0]


@pytest.mark.parametrize("cls", FIELDS)
def test_held_level_injects_once(cls):
    f = cls(300, seed=4)
    f.step(0.025, QUIET)  # below threshold: nothing
    assert f.norm() == 0.0
    f.step(0.025, _hit(3))
    n1 = f.norm()
    assert n1 > 0.0
    for _ in range(80):  # 2 s held above THRESHOLD, past the cooldown: no re-injection
        f.step(0.025, _hit(3))
        assert f.norm() <= n1 + 1e-12


@pytest.mark.parametrize("cls", FIELDS)
def test_rearm_needs_fall_below_hysteresis(cls):
    f = cls(300, seed=4)
    f.step(0.025, _hit(3))
    for _ in range(20):  # past the cooldown, level dips to between 0.7*T and T: still disarmed
        f.step(0.025, np.full(7, 0.0) + np.where(np.arange(7) == 3, 0.25, 0.05))
    n = f.norm()
    f.step(0.025, _hit(3))
    assert f.norm() <= n + 1e-12
    for _ in range(20):  # below 0.7 * THRESHOLD: re-arms
        f.step(0.025, QUIET)
    n = f.norm()
    f.step(0.025, _hit(3))
    assert f.norm() > 1.5 * n  # a second packet joined the first


@pytest.mark.parametrize("cls", FIELDS)
def test_broadband_step_injects_nothing(cls):
    f = cls(300, seed=5)
    f.step(0.025, np.full(7, 0.9))  # clap: all bands jump together
    assert f.norm() == 0.0
    f.step(0.025, _hit(0, 1, 2, 3))  # 4 bands is still broadband (held bands re-arm normally)
    assert f.norm() == 0.0
    f.step(0.025, QUIET)
    f.step(0.025, _hit(0, 1, 2))  # 3 bands is not
    assert f.norm() > 0.0


@pytest.mark.parametrize("cls", FIELDS)
def test_silence_renders_black(cls):
    f = cls(300, seed=6)
    for _ in range(40):
        f.step(0.025, QUIET)
    assert not f.render().any()


@pytest.mark.parametrize("cls", FIELDS)
def test_faint_packet_is_not_stretched(cls):
    f = cls(300, seed=6)
    f.step(0.025, _hit(3, level=0.31))
    assert f.render().max() < 0.4 * 255


def test_brightness_proportional_to_density():
    norm = wave.PeakNormalizer()
    p = np.array([0.0, 0.02, 0.5, 1.0, 2.0])
    norm.update(0.025, p)  # ref = 2.0
    v = norm(p)
    assert v[0] == 0.0 and v[1] == 0.0  # below FLOOR: black
    assert v[4] == 1.0
    assert v[3] == pytest.approx((0.5 - wave.FLOOR) / (1 - wave.FLOOR))
    assert v[3] / v[2] > 1.0 and np.all(np.diff(v) >= 0)


def test_injection_spans_middle_of_strip():
    f = wave.BloomField(300, seed=7)
    assert f.centre(0) == pytest.approx(0.2) and f.centre(6) == pytest.approx(0.8)
    w = wave.WaveField(300, seed=7, g=0.0)
    w.step(0.025, _hit(0))
    assert abs(int(np.abs(w.psi).argmax()) - 60) <= 2  # 20% of 300 LEDs
    assert np.abs(w.psi[:15]).max() < 0.05 * np.abs(w.psi).max()


def test_bloom_packet_stays_put_and_widens():
    f = wave.BloomField(300, seed=8)
    f.step(0.025, _hit(2))
    c0, s0 = _width(np.abs(f.psi[2]) ** 2, f._x)
    for _ in range(80):  # 2 s
        f.step(0.025, QUIET)
    c1, s1 = _width(np.abs(f.psi[2]) ** 2, f._x)
    assert abs(c1 - c0) * 300 < 2.0  # within 2 LEDs
    assert s1 > 2.0 * s0
    assert s0 == pytest.approx(wave.BLOOM_SIGMA, rel=0.1)


def test_bloom_colour_follows_band_hue():
    f = wave.BloomField(300, seed=9)
    f.step(0.025, _hit(5))  # band 5 alone: hue 5/7 * 0.75 (violet-blue)
    out = f.render().astype(int)
    c = int(np.abs(f.psi[5]).argmax())
    expect = (wave.hsv_to_rgb(5 / 7 * wave.BLOOM_HUE_SPAN, 1.0, 1.0)[0]).astype(int)
    assert out[c].argmax() == expect.argmax() and out[c].max() > 0


def test_soliton_holds_width_linear_spreads():
    def fwhm(f):
        p = np.abs(f.psi) ** 2
        return float((p > p.max() / 2).sum()) / f.n

    ratio = {}
    for g in (wave.G, 0.0):
        f = wave.WaveField(300, seed=10, g=g)
        f.inject(0.5, 1.0, 0.0)
        w0 = fwhm(f)
        for _ in range(120):  # 3 s
            f.step(0.025, np.zeros(7))
        ratio[g] = fwhm(f) / w0
    assert ratio[wave.G] < 3.0  # damping widens a soliton (1.6x) but it does not disperse
    assert ratio[0.0] > 6.0
    assert ratio[0.0] > 2.0 * ratio[wave.G]


def test_zero_g_is_linear():
    a = wave.WaveField(300, seed=11, g=0.0)
    a.inject(0.5, 1.0, wave.K0)
    for _ in range(20):
        a.step(0.025, np.zeros(7))
    # linear: doubling the amplitude doubles the field
    b = wave.WaveField(300, seed=11, g=0.0)
    b.inject(0.5, 2.0, wave.K0)
    for _ in range(20):
        b.step(0.025, np.zeros(7))
    assert np.allclose(b.psi, 2 * a.psi)


@pytest.mark.parametrize("cls", FIELDS)
def test_render_time_bound(cls):
    f = cls(300, seed=5)
    f.step(0.025, _hit(3))
    t0 = time.perf_counter()
    for _ in range(20):
        f.step(0.025, QUIET)
        f.render()
    assert (time.perf_counter() - t0) / 20 < 0.005
