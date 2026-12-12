"""NoiseGate: room noise must not light the music bars. Synthetic signals, fake dt."""

import numpy as np

from ledroom import features

RATE, N = 16000, 1024
EDGES = (40, 120, 250, 500, 1000, 2000, 4000, 7900)
DT = N / RATE
T = np.arange(N) / RATE


def _gate() -> features.NoiseGate:
    return features.NoiseGate(len(EDGES) - 1, RATE, EDGES)


def _step(g, block, dt=DT):
    return g.update(block, features.band_levels(block, RATE, EDGES), dt)


def _noise(rng, amp):
    return amp * rng.standard_normal(N)


def _music(rng, amp=0.1):
    freqs = [110, 220, 330, 440, 660, 880, 1320, 1760, 2640, 3520]
    x = sum(np.sin(2 * np.pi * f * T + rng.uniform(0, 6)) for f in freqs)
    return amp * x + 0.001 * rng.standard_normal(N)


def test_flatness_separates_noise_from_music():
    rng = np.random.default_rng(1)
    white = [features.spectral_flatness(_noise(rng, 0.1), RATE, 40, 7900) for _ in range(50)]
    music = [features.spectral_flatness(_music(rng), RATE, 40, 7900) for _ in range(50)]
    assert min(white) > 0.45 and max(music) < 0.1


def test_white_noise_burst_is_dark_at_once():
    rng = np.random.default_rng(2)
    g = _gate()
    for _ in range(40):  # quiet room
        _step(g, _noise(rng, 1e-4))
    out = [_step(g, _noise(rng, 0.2)) for _ in range(10)]  # sudden loud burst
    assert max(o.max() for o in out) < 0.1


def test_steady_noise_settles_to_zero():
    rng = np.random.default_rng(3)
    g = _gate()
    for _ in range(300):
        out = _step(g, _noise(rng, 0.02))
    assert out.max() == 0.0


def test_pink_noise_after_settling_is_zero():
    rng = np.random.default_rng(4)
    g = _gate()
    for _ in range(300):
        spec = np.fft.rfft(rng.standard_normal(N)) / np.sqrt(np.maximum(np.arange(N // 2 + 1), 1))
        out = _step(g, 0.5 * np.fft.irfft(spec, N))
    assert out.max() < 0.05


def test_music_over_quiet_room_reaches_high_levels():
    rng = np.random.default_rng(5)
    g = _gate()
    for _ in range(40):
        _step(g, _noise(rng, 1e-4))
    for _ in range(20):
        out = _step(g, _music(rng))
    assert out.max() > 0.9
    assert (out > 0.3).sum() >= 4  # the chord's partials span several bands


def test_music_over_steady_noise_still_lights():
    rng = np.random.default_rng(6)
    g = _gate()
    for _ in range(100):
        _step(g, _noise(rng, 0.002))
    for _ in range(20):
        out = _step(g, _music(rng, 0.2) + _noise(rng, 0.002))
    assert out.max() > 0.7


def test_smoothing_attack_faster_than_release():
    g = _gate()
    quiet = np.full(7, -90.0)
    loud = np.full(7, -20.0)
    tone = np.sin(2 * np.pi * 440 * T)
    g.update(tone, quiet, 0.01)
    dt = 0.01
    rise = []
    for _ in range(30):
        rise.append(g.update(tone, loud, dt)[0])
    top = rise[-1]
    fall = []
    for _ in range(30):
        fall.append(g.update(tone, quiet, dt)[0])
    # one attack time constant (30 ms) is ~63% of the way up, release is slower
    t_up = next(i for i, v in enumerate(rise) if v >= 0.63 * top)
    t_dn = next(i for i, v in enumerate(fall) if v <= 0.37 * top)
    assert t_up < t_dn
    assert (t_up + 1) * dt <= 0.06
    assert 0.1 <= (t_dn + 1) * dt <= 0.3


def test_onset_suppressed_on_noise_not_on_music():
    rng = np.random.default_rng(7)
    g = _gate()
    floor = features.NoiseFloor()
    for _ in range(50):  # steady noise: the block level is the floor
        block = _noise(rng, 0.02)
        floor_db = floor.update(features.rms_dbfs(block), DT)
        _step(g, block)
    assert not g.onset_ok(features.rms_dbfs(block), floor_db)
    assert g.onset_ok(-20.0, -80.0)
    assert not g.onset_ok(-77.0, -80.0)  # within margin of the floor


def test_loud_white_noise_burst_still_fires_an_onset():
    rng = np.random.default_rng(8)
    g = _gate()
    floor = features.NoiseFloor()
    ons = features.OnsetDetector(RATE)
    for i in range(50):
        block = _noise(rng, 1e-3)
        floor_db = floor.update(features.rms_dbfs(block), DT)
        ons.update(block, i * DT)
    burst = _noise(rng, 0.3)
    _, fired = ons.update(burst, 50 * DT)
    _step(g, burst)
    assert g.flatness > 0.4  # broadband, like a clap
    assert fired and g.onset_ok(features.rms_dbfs(burst), floor_db)
