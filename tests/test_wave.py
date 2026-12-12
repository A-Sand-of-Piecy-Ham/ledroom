"""Wave and bloom modes: Schroedinger field invariants (owner-requested, 2026-12-12).

The fields are driven by tonal-peak tracks (ledroom.peaks.Peak), one packet per track birth.
"""

import copy
import time

import numpy as np
import pytest

from ledroom import wave
from ledroom.peaks import Peak

FIELDS = (wave.WaveField, wave.BloomField)
QUIET: list[Peak] = []


def _born(*hz: float, level: float = 0.9) -> list[Peak]:
    return [Peak(f, level, True) for f in hz]


def _held(*hz: float, level: float = 0.9) -> list[Peak]:
    return [Peak(f, level, False) for f in hz]


def _width(p: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """(centroid, std) of the density p over positions x."""
    c = float((p * x).sum() / p.sum())
    return c, float(np.sqrt((p * (x - c) ** 2).sum() / p.sum()))


@pytest.mark.parametrize("cls", FIELDS)
def test_no_nan_after_random_driving(cls):
    rng = np.random.default_rng(1)
    f = cls(300, seed=2)
    for _ in range(1000):
        f.step(
            0.025,
            [
                Peak(float(rng.uniform(60, 5000)), float(rng.random()), bool(rng.random() < 0.3))
                for _ in range(5)
            ],
        )
    assert np.isfinite(f.psi).all()
    out = f.render()
    assert out.shape == (300, 3) and out.dtype == np.uint8


def test_norm_non_increasing_without_injection():
    f = wave.WaveField(300, seed=3, g=0.0)
    f.inject(0.5, 1.0, wave.K0)
    norms = []
    for _ in range(200):
        f.step(0.025, QUIET)
        norms.append(f.norm())
    assert all(b <= a + 1e-12 for a, b in zip(norms, norms[1:], strict=False))
    assert norms[-1] < norms[0]


@pytest.mark.parametrize("cls", FIELDS)
def test_held_track_injects_once(cls):
    f = cls(300, seed=4)
    f.step(0.025, QUIET)
    assert f.norm() == 0.0
    f.step(0.025, _born(500.0))
    n1 = f.norm()
    assert n1 > 0.0
    for _ in range(80):  # 2 s held: not born again, so no further packet
        f.step(0.025, _held(500.0))
        assert f.norm() <= n1 + 1e-12


@pytest.mark.parametrize("cls", FIELDS)
def test_reborn_track_injects_again(cls):
    f = cls(300, seed=4)
    f.step(0.025, _born(500.0))
    for _ in range(20):
        f.step(0.025, QUIET)
    n = f.norm()
    control = copy.deepcopy(f)
    control.step(0.025, QUIET)
    f.step(0.025, _born(500.0))
    # A second packet joined the first (random relative phase, so compare to the field
    # without it rather than the norm, which interference can lower).
    assert np.sum(np.abs(f.psi - control.psi) ** 2) / f.n > 0.5 * n


@pytest.mark.parametrize("cls", FIELDS)
def test_simultaneous_births_all_inject(cls):
    """No broadband guard: a four-note chord (four births in one step) injects four packets."""
    one = cls(300, seed=5)
    one.step(0.025, _born(220.0))
    four = cls(300, seed=5)
    four.step(0.025, _born(220.0, 330.0, 500.0, 800.0))
    assert four.norm() > 3.0 * one.norm()


@pytest.mark.parametrize("cls", FIELDS)
def test_silence_renders_black(cls):
    f = cls(300, seed=6)
    for _ in range(40):
        f.step(0.025, QUIET)
    assert not f.render().any()


@pytest.mark.parametrize("cls", FIELDS)
def test_faint_packet_is_not_stretched(cls):
    f = cls(300, seed=6)
    f.step(0.025, _born(500.0, level=0.31))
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
    assert wave.position(80.0) == pytest.approx(0.1) and wave.position(4000.0) == pytest.approx(0.9)
    w = wave.WaveField(300, seed=7, g=0.0)
    w.step(0.025, _born(80.0))
    assert abs(int(np.abs(w.psi).argmax()) - 30) <= 2  # 10% of 300 LEDs
    assert np.abs(w.psi[:3]).max() < 0.05 * np.abs(w.psi).max()


def test_bloom_packet_stays_put_and_widens():
    f = wave.BloomField(300, seed=8)
    f.step(0.025, _born(500.0))
    b = f.field_for(wave.position(500.0))
    c0, s0 = _width(np.abs(f.psi[b]) ** 2, f._x)
    for _ in range(80):  # 2 s
        f.step(0.025, QUIET)
    c1, s1 = _width(np.abs(f.psi[b]) ** 2, f._x)
    assert abs(c1 - c0) * 300 < 2.0  # within 2 LEDs
    assert s1 > 2.0 * s0
    assert s0 == pytest.approx(wave.BLOOM_SIGMA, rel=0.1)


def test_bloom_colour_follows_frequency_hue():
    f = wave.BloomField(300, seed=9)
    hz = 80.0 * 50.0 ** (11 / 15)  # centre of field 11 of 16
    f.step(0.025, _born(hz))
    assert f.field_for(wave.position(hz)) == 11
    out = f.render().astype(int)
    c = int(np.abs(f.psi[11]).argmax())
    expect = (wave.hsv_to_rgb(11 / 15 * wave.BLOOM_HUE_SPAN, 1.0, 1.0)[0]).astype(int)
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
            f.step(0.025, QUIET)
        ratio[g] = fwhm(f) / w0
    assert ratio[wave.G] < 3.0  # damping widens a soliton (1.6x) but it does not disperse
    assert ratio[0.0] > 6.0
    assert ratio[0.0] > 2.0 * ratio[wave.G]


def test_zero_g_is_linear():
    a = wave.WaveField(300, seed=11, g=0.0)
    a.inject(0.5, 1.0, wave.K0)
    for _ in range(20):
        a.step(0.025, QUIET)
    # linear: doubling the amplitude doubles the field
    b = wave.WaveField(300, seed=11, g=0.0)
    b.inject(0.5, 2.0, wave.K0)
    for _ in range(20):
        b.step(0.025, QUIET)
    assert np.allclose(b.psi, 2 * a.psi)


@pytest.mark.parametrize("cls", FIELDS)
def test_render_time_bound(cls):
    f = cls(300, seed=5)
    f.step(0.025, _born(500.0))
    t0 = time.perf_counter()
    for _ in range(20):
        f.step(0.025, QUIET)
        f.render()
    assert (time.perf_counter() - t0) / 20 < 0.005
