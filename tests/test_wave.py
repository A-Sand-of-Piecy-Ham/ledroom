"""Wave mode: Schroedinger field invariants (owner-requested mode, 2026-12-12)."""

import time

import numpy as np

from ledroom import wave


def test_no_nan_after_random_driving():
    rng = np.random.default_rng(1)
    f = wave.WaveField(300, seed=2)
    for _ in range(1000):
        f.step(0.025, rng.random(6), onset=bool(rng.random() < 0.1))
    assert np.isfinite(f.psi).all()
    out = f.render()
    assert out.shape == (300, 3) and out.dtype == np.uint8


def test_norm_non_increasing_without_injection():
    f = wave.WaveField(300, seed=3)
    f.inject(0.5, 1.0, wave.K0)
    norms = []
    for _ in range(200):
        f.step(0.025, np.zeros(6))
        norms.append(f.norm())
    assert all(b <= a + 1e-12 for a, b in zip(norms, norms[1:], strict=False))
    assert norms[-1] < norms[0]


def test_rate_limit_and_threshold():
    f = wave.WaveField(300, seed=4)
    f.step(0.025, np.full(6, 0.1))  # below threshold: nothing
    assert f.norm() == 0.0
    f.step(0.025, np.full(6, 1.0))
    n1 = f.norm()
    f.step(0.025, np.full(6, 1.0))  # inside the cooldown: no second packet
    assert f.norm() <= n1


def test_render_time_bound():
    f = wave.WaveField(300, seed=5)
    f.inject(0.5, 1.0, wave.K0)
    t0 = time.perf_counter()
    for _ in range(20):
        f.step(0.025, np.zeros(6))
        f.render()
    assert (time.perf_counter() - t0) / 20 < 0.005
