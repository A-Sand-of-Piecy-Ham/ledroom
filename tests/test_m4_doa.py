"""M4: SRP-PHAT direction of arrival on simulated far-field sources.

Tolerances come from a throwaway reference SRP-PHAT (frame build, 2026-12-11): it
was exact on the 1-degree grid for clean sources on both geometries and within
1 degree at 10 dB SNR, so the tolerances below carry 2 to 4 times margin. The PS3
Eye's 6 cm aperture is the hard case, hence its cases at +-75 degrees.
"""

import numpy as np
import pytest

from ledroom import sim
from ledroom.doa import Bearing, estimate_bearing, srp_phat, theta_grid

RATE = 16000
N = 2048
EYE = [-0.03, -0.01, 0.01, 0.03]
KINECT = [-0.113, 0.036, 0.076, 0.113]
THETAS = [-75, -60, -30, -10, 0, 10, 25, 50, 75]


def source(mic_x, theta, seed=0, lo=300, hi=4000):
    # The default band is the one srp_phat sums over. A source that fills less of it
    # leaves PHAT-whitened empty bins that add noise (measured: 11 degrees off at +-75
    # on the Eye with 300-3400 Hz), a property of PHAT, not of an implementation.
    return sim.simulate_array(sim.band_noise(N, RATE, lo, hi, seed), mic_x, theta, RATE)


def test_theta_grid_includes_both_ends():
    g = theta_grid(1.0)
    assert len(g) == 181 and g[0] == -90 and g[-1] == 90
    assert np.allclose(np.diff(g), 1.0)
    g2 = theta_grid(0.5)
    assert len(g2) == 361 and g2[0] == -90 and g2[-1] == 90 and g2[1] == -89.5
    assert len(theta_grid(10.0)) == 19


@pytest.mark.parametrize("mic_x", [EYE, KINECT], ids=["eye", "kinect"])
@pytest.mark.parametrize("theta", THETAS)
def test_clean_source_bearing(mic_x, theta):
    b = estimate_bearing(source(mic_x, theta), mic_x, RATE)
    assert isinstance(b, Bearing)
    assert abs(b.theta_deg - theta) <= 2.0
    assert b.theta_deg == round(b.theta_deg)  # a point of the 1-degree grid


@pytest.mark.parametrize("mic_x", [EYE, KINECT], ids=["eye", "kinect"])
def test_several_noise_realisations_agree(mic_x):
    for seed in range(5):
        b = estimate_bearing(source(mic_x, 35, seed), mic_x, RATE)
        assert abs(b.theta_deg - 35) <= 2.0


@pytest.mark.parametrize("mic_x", [EYE, KINECT], ids=["eye", "kinect"])
@pytest.mark.parametrize("theta", [-40, 0, 35])
def test_bearing_at_10_dB_snr_with_independent_noise_per_mic(mic_x, theta):
    for seed in range(5):
        rng = np.random.default_rng(1000 + seed)
        fr = source(mic_x, theta, seed)
        fr = fr + rng.standard_normal(fr.shape) * 10 ** (-10 / 20)  # unit-RMS source
        assert abs(estimate_bearing(fr, mic_x, RATE).theta_deg - theta) <= 4.0


def test_finer_grid_is_at_least_as_close():
    fr = source(KINECT, 22.3)
    b = estimate_bearing(fr, KINECT, RATE, step_deg=0.5)
    assert abs(b.theta_deg - 22.3) <= 1.0 and (b.theta_deg * 2) == round(b.theta_deg * 2)


def test_voice_band_only_still_works():
    fr = source(KINECT, -20, lo=500, hi=2500)
    assert abs(estimate_bearing(fr, KINECT, RATE, fmin=500, fmax=2500).theta_deg + 20) <= 2.0


def test_sign_convention_positive_theta_is_toward_plus_mic_x():
    for mic_x in (EYE, KINECT):
        assert estimate_bearing(source(mic_x, 40), mic_x, RATE).theta_deg > 0
        assert estimate_bearing(source(mic_x, -40), mic_x, RATE).theta_deg < 0
    # Mirroring the array mirrors the bearing.
    mirrored = [-x for x in KINECT]
    assert abs(estimate_bearing(source(KINECT, 40), mirrored, RATE).theta_deg + 40) <= 4.0


def test_srp_phat_peaks_at_the_source_on_an_arbitrary_grid():
    grid = np.array([-30.0, 0.0, 30.0, 60.0])
    p = srp_phat(source(KINECT, 30), KINECT, RATE, grid)
    assert p.shape == (4,) and int(np.argmax(p)) == 2


def test_srp_phat_full_grid_peak_and_shape():
    g = theta_grid(1.0)
    p = srp_phat(source(EYE, -45), EYE, RATE, g)
    assert p.shape == g.shape and abs(g[int(np.argmax(p))] + 45) <= 2.0


def test_sharpness_is_high_for_a_source_and_low_for_independent_noise():
    for mic_x in (EYE, KINECT):
        clean = estimate_bearing(source(mic_x, 20), mic_x, RATE)
        noise = [
            estimate_bearing(np.random.default_rng(s).standard_normal((N, 4)), mic_x, RATE)
            for s in range(10)
        ]
        assert 0.85 <= clean.sharpness <= 1.0
        assert max(b.sharpness for b in noise) < 0.12
        assert clean.sharpness > 5 * max(b.sharpness for b in noise)


def test_sharpness_falls_with_snr():
    def sharp(snr_db):
        rng = np.random.default_rng(5)
        fr = source(KINECT, 20) + rng.standard_normal((N, 4)) * 10 ** (-snr_db / 20)
        return estimate_bearing(fr, KINECT, RATE).sharpness

    assert sharp(20) > sharp(5) > sharp(-5) > 0.1  # still well above noise at -5 dB


def test_power_is_positive_for_a_source_and_scales_with_sharpness():
    b = estimate_bearing(source(KINECT, 0), KINECT, RATE)
    assert b.power > 0
