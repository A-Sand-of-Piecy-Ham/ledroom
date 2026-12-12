"""M3: music and voice features, on synthetic signals."""

import numpy as np
import pytest

from ledroom import sim
from ledroom.features import (
    FLOOR_DB,
    Agc,
    NoiseFloor,
    OnsetDetector,
    band_levels,
    is_voice,
    rms_dbfs,
)

RATE = 16000
EDGES = (40, 120, 250, 500, 1000, 2000, 4000, 7900)


def tone(f, n=1024, amp=1.0, start=0):
    return amp * np.sin(2 * np.pi * f * (start + np.arange(n)) / RATE)


# --- rms_dbfs -------------------------------------------------------------------------


def test_rms_of_a_full_scale_sine():
    assert rms_dbfs(tone(1000, 16000)) == pytest.approx(-3.01, abs=0.02)


def test_rms_scales_6_dB_per_halving():
    x = tone(500, 8000, 0.8)
    assert rms_dbfs(x * 0.5) - rms_dbfs(x) == pytest.approx(-6.02, abs=0.01)
    assert rms_dbfs(np.full(100, 0.5)) == pytest.approx(-6.02, abs=0.01)


def test_rms_silence_and_tiny_signals_are_floored():
    assert rms_dbfs(np.zeros(512)) == FLOOR_DB == -120.0
    assert rms_dbfs(np.full(512, 1e-9)) == FLOOR_DB


# --- band_levels ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "f, band", [(80, 0), (180, 1), (350, 2), (700, 3), (1500, 4), (3000, 5), (6000, 6)]
)
def test_band_levels_puts_a_tone_in_its_band(f, band):
    lv = band_levels(tone(f), RATE, EDGES)
    assert lv.shape == (len(EDGES) - 1,)
    assert int(np.argmax(lv)) == band
    others = np.delete(lv, band)
    assert lv[band] - others.max() > 20.0


def test_band_levels_follow_amplitude_in_dB():
    a = band_levels(tone(1500, 1024, 0.2), RATE, EDGES)
    b = band_levels(tone(1500, 1024, 0.4), RATE, EDGES)
    assert b[4] - a[4] == pytest.approx(6.02, abs=0.1)


def test_band_levels_silence_is_the_floor():
    assert (band_levels(np.zeros(1024), RATE, EDGES) == FLOOR_DB).all()


def test_band_levels_scale_is_fixed_for_a_given_n():
    x = tone(700)
    assert np.array_equal(band_levels(x, RATE, EDGES), band_levels(x.copy(), RATE, EDGES))
    both = band_levels(tone(700) + tone(3000), RATE, EDGES)
    assert both[3] > both[2] and both[5] > both[6]


def test_band_levels_custom_edges_set_the_band_count():
    assert band_levels(tone(500), RATE, (100, 400, 800, 1600)).shape == (3,)


# --- Agc ------------------------------------------------------------------------------


def test_agc_first_update_sets_the_peak():
    agc = Agc(2)
    out = agc.update(np.array([-20.0, -50.0]), 0.0)
    assert np.allclose(out, [1.0, 1.0])


def test_agc_maps_the_range_to_zero_one():
    agc = Agc(2, decay_db_per_s=6.0, range_db=30.0)
    agc.update(np.array([-20.0, -50.0]), 0.0)
    out = agc.update(np.array([-35.0, -80.0]), 0.0)
    assert out[0] == pytest.approx(0.5) and out[1] == pytest.approx(0.0)
    assert agc.update(np.array([-10.0, -50.0]), 0.0)[0] == pytest.approx(1.0)  # a new peak


def test_agc_peak_decays_with_time():
    agc = Agc(1, decay_db_per_s=6.0, range_db=30.0)
    assert agc.update(np.array([-10.0]), 0.1)[0] == pytest.approx(1.0)
    assert agc.update(np.array([-100.0]), 10.0)[0] == pytest.approx(0.0)  # peak now -70
    assert agc.update(np.array([-85.0]), 0.0)[0] == pytest.approx(0.5)  # -70 - 15: half of 30


def test_agc_output_is_always_in_range():
    rng = np.random.default_rng(0)
    agc = Agc(4)
    for _ in range(200):
        out = agc.update(rng.uniform(-100, 0, 4), 0.025)
        assert out.shape == (4,) and (out >= 0).all() and (out <= 1).all()


# --- OnsetDetector --------------------------------------------------------------------

HOP = 1024
DT = HOP / RATE


def frames_with_clicks(n_frames, clicks, seed=0, noise=1e-3, tone_amp=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_frames):
        x = noise * rng.standard_normal(HOP)
        if tone_amp:
            x += tone(440, HOP, tone_amp, start=k * HOP)
        if k in clicks:
            x[100:164] += 0.5 * rng.standard_normal(64)
        out.append(x)
    return out


def run_detector(frames, **kw):
    det = OnsetDetector(RATE, **kw)
    return [det.update(x, k * DT) for k, x in enumerate(frames)]


WARMUP = 5  # frames before the median has any history; what fires then is not specified


def n_fired(res) -> int:
    return sum(f for _, f in res[WARMUP:])


def test_onsets_fire_once_per_click_within_one_frame():
    clicks = [15, 30, 45, 60]
    res = run_detector(frames_with_clicks(75, clicks))
    fired = [k for k, (_, f) in enumerate(res) if f and k >= WARMUP]
    assert len(fired) == len(clicks)
    for c, k in zip(clicks, fired, strict=False):
        assert 0 <= k - c <= 1


def test_onset_strength_is_in_range_and_zero_when_not_fired():
    res = run_detector(frames_with_clicks(40, [20]))
    for strength, fired in res:
        assert 0.0 <= strength <= 1.0
        if not fired:
            assert strength == 0.0
    assert any(s > 0 for s, f in res if f)


def test_steady_tone_fires_nothing_after_the_first_frames():
    res = run_detector(frames_with_clicks(80, [], tone_amp=0.3))
    assert n_fired(res) == 0


def test_first_frame_never_fires():
    loud = 0.8 * np.random.default_rng(1).standard_normal(HOP)
    assert run_detector([loud])[0][1] is False


def test_refractory_period_suppresses_a_close_second_onset():
    frames = frames_with_clicks(60, [30, 32])  # 2 frames = 128 ms apart
    assert n_fired(run_detector(frames, refractory_s=0.1)) == 2
    assert n_fired(run_detector(frames, refractory_s=0.3)) == 1


def test_quiet_clicks_below_min_flux_do_not_fire():
    res = run_detector(frames_with_clicks(40, [20]), min_flux=1e6)
    assert n_fired(res) == 0


# --- NoiseFloor -----------------------------------------------------------------------


def test_noise_floor_starts_at_the_first_value():
    assert NoiseFloor().update(-40.0, 0.1) == pytest.approx(-40.0)


def test_noise_floor_falls_at_once_and_rises_slowly():
    nf = NoiseFloor(rise_db_per_s=1.0)
    nf.update(-40.0, 0.1)
    assert nf.update(-60.0, 0.1) == pytest.approx(-60.0)
    assert nf.update(-20.0, 2.0) == pytest.approx(-58.0)  # 1 dB/s for 2 s
    assert nf.update(-20.0, 1.0) == pytest.approx(-57.0)


def test_noise_floor_never_overshoots_the_level():
    nf = NoiseFloor(rise_db_per_s=1.0)
    nf.update(-60.0, 0.1)
    assert nf.update(-59.5, 100.0) == pytest.approx(-59.5)


# --- is_voice -------------------------------------------------------------------------


def level(x, db):
    return x * 10 ** (db / 20) / np.sqrt(np.mean(x**2))


def test_voice_band_noise_above_the_floor_is_voice():
    x = level(sim.band_noise(1024, RATE, 300, 3400, seed=1), -30)
    assert is_voice(x, RATE, floor_db=-60.0) is True


def test_silence_is_not_voice():
    assert is_voice(np.zeros(1024), RATE, floor_db=-60.0) is False
    assert is_voice(np.zeros(1024), RATE, floor_db=FLOOR_DB) is False


def test_loud_tone_outside_the_voice_band_is_not_voice():
    assert is_voice(tone(6000, 1024, 0.5), RATE, floor_db=-60.0) is False


def test_wideband_noise_is_not_voice():
    x = level(np.random.default_rng(2).standard_normal(1024), -30)  # ~39% in 300-3400 Hz
    assert is_voice(x, RATE, floor_db=-60.0) is False


def test_voice_must_clear_the_margin():
    x = level(sim.band_noise(1024, RATE, 300, 3400, seed=1), -55)
    assert is_voice(x, RATE, floor_db=-60.0) is False  # only 5 dB up
    assert is_voice(x, RATE, floor_db=-60.0, margin_db=3.0) is True
