"""M1: colour conversion, strip geometry, the current cap, and the effects."""

import numpy as np
import pytest

from ledroom import effects, leds

MA, IDLE = 20.0, 1.0

# --- hsv_to_rgb -----------------------------------------------------------------------


@pytest.mark.parametrize("h, rgb", [(0, (255, 0, 0)), (1 / 3, (0, 255, 0)), (2 / 3, (0, 0, 255))])
def test_hsv_primaries(h, rgb):
    out = leds.hsv_to_rgb(h, 1.0, 1.0)
    assert out.shape == (1, 3) and out.dtype == np.uint8
    assert tuple(out[0]) == rgb


def test_hsv_secondaries_and_grey():
    assert tuple(leds.hsv_to_rgb(1 / 6, 1, 1)[0]) == (255, 255, 0)
    assert tuple(leds.hsv_to_rgb(0.5, 1, 1)[0]) == (0, 255, 255)
    grey = leds.hsv_to_rgb(0.3, 0, 0.5)[0]
    assert grey[0] == grey[1] == grey[2] and grey[0] in (127, 128)
    assert not leds.hsv_to_rgb(0.7, 1, 0).any()


def test_hsv_hue_wraps():
    for h in (0.25, 0.9, 0.0):
        assert np.array_equal(leds.hsv_to_rgb(h + 1.0, 1, 1), leds.hsv_to_rgb(h, 1, 1))
    assert np.array_equal(leds.hsv_to_rgb(-0.1, 1, 1), leds.hsv_to_rgb(0.9, 1, 1))
    assert tuple(leds.hsv_to_rgb(1.0, 1, 1)[0]) == (255, 0, 0)


def test_hsv_midpoint_is_rounded_not_truncated():
    r, g, b = leds.hsv_to_rgb(0.25, 1, 1)[0]  # yellow-green: r is 127.5 before rounding
    assert g == 255 and b == 0 and r in (127, 128)


def test_hsv_clips_s_and_v():
    assert np.array_equal(leds.hsv_to_rgb(0.1, 2.0, 1.0), leds.hsv_to_rgb(0.1, 1.0, 1.0))
    assert np.array_equal(leds.hsv_to_rgb(0.1, 1.0, 5.0), leds.hsv_to_rgb(0.1, 1.0, 1.0))
    assert not leds.hsv_to_rgb(0.1, 1.0, -1.0).any()


def test_hsv_arrays():
    out = leds.hsv_to_rgb(np.array([0, 1 / 3, 2 / 3]), np.ones(3), np.array([1, 0.5, 0.0]))
    assert out.shape == (3, 3) and out.dtype == np.uint8
    assert tuple(out[0]) == (255, 0, 0)
    assert out[1, 1] in (127, 128) and out[1, 0] == 0 and out[1, 2] == 0
    assert not out[2].any()


# --- led_positions --------------------------------------------------------------------


def test_positions_straight_line_even_spacing():
    p = leds.led_positions([(0, 0), (4, 0)], 5)
    assert p.shape == (5, 2)
    assert np.allclose(p, [[0, 0], [1, 0], [2, 0], [3, 0], [4, 0]])


def test_positions_endpoints_for_any_count():
    path = [(1.0, 2.0), (4.0, 6.0)]
    for n in (2, 3, 17, 300):
        p = leds.led_positions(path, n)
        assert np.allclose(p[0], path[0]) and np.allclose(p[-1], path[-1])
        step = np.linalg.norm(np.diff(p, axis=0), axis=1)
        assert np.allclose(step, 5.0 / (n - 1))


def test_positions_multi_segment_is_even_by_arc_length():
    p = leds.led_positions([(0, 0), (3, 0), (3, 4)], 8)  # 7 m of path, 8 LEDs: 1 m apart
    want = [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4)]
    assert np.allclose(p, want)


def test_positions_three_segments_endpoints_and_spacing():
    path = [(0, 0), (2, 0), (2, 1), (0, 1)]  # 5 m
    p = leds.led_positions(path, 11)
    assert np.allclose(p[0], (0, 0)) and np.allclose(p[-1], (0, 1))
    assert np.allclose(p[4], (2, 0.0)) and np.allclose(p[6], (2, 1.0))  # corners at 2 m and 3 m


def test_positions_single_led_sits_at_the_start():
    assert np.allclose(leds.led_positions([(2, 3), (5, 3)], 1), [[2, 3]])


def test_positions_zero_length_path_raises():
    with pytest.raises(ValueError):
        leds.led_positions([(1, 1), (1, 1)], 10)


# --- current estimate and cap ---------------------------------------------------------


def test_estimate_current_formula():
    full = np.full((10, 3), 255, np.uint8)
    assert leds.estimate_current_a(full, MA, IDLE) == pytest.approx((30 * MA + 10 * IDLE) / 1000)
    assert leds.estimate_current_a(np.zeros((10, 3), np.uint8), MA, IDLE) == pytest.approx(0.01)
    one = np.zeros((4, 3), np.uint8)
    one[0, 0] = 255
    assert leds.estimate_current_a(one, MA, 0.0) == pytest.approx(0.02)


def test_limit_under_cap_is_identity():
    rgb = np.random.default_rng(0).integers(0, 40, (50, 3)).astype(np.uint8)
    cap = leds.estimate_current_a(rgb, MA, IDLE) + 0.5
    out = leds.limit_current(rgb, cap, MA, IDLE)
    assert np.array_equal(out, rgb) and out.dtype == np.uint8


@pytest.mark.parametrize("cap", [0.3, 1.0, 2.5, 5.0])
def test_limit_never_exceeds_cap(cap):
    rng = np.random.default_rng(int(cap * 10))
    for _ in range(20):
        rgb = rng.integers(0, 256, (300, 3)).astype(np.uint8)
        out = leds.limit_current(rgb, cap, MA, IDLE)
        assert out.shape == rgb.shape and out.dtype == np.uint8
        assert leds.estimate_current_a(out, MA, IDLE) <= cap + 1e-12


def test_limit_brings_a_full_white_strip_down_close_to_the_cap():
    rgb = np.full((300, 3), 255, np.uint8)
    out = leds.limit_current(rgb, 7.0, MA, IDLE)
    cur = leds.estimate_current_a(out, MA, IDLE)
    assert 6.5 <= cur <= 7.0  # scaled, not zeroed


def test_limit_keeps_hue_ratios():
    rgb = np.tile(np.array([200, 100, 50], np.uint8), (300, 1))
    out = leds.limit_current(rgb, 2.0, MA, IDLE)
    assert (out < rgb).all() and (out > 0).all()
    assert np.all(out == out[0])  # identical pixels stay identical
    r, g, b = (int(v) for v in out[0])
    assert abs(r - 2 * g) <= 2 and abs(g - 2 * b) <= 2  # ratios 4:2:1 up to flooring


def test_limit_does_not_modify_its_input():
    rgb = np.full((20, 3), 255, np.uint8)
    before = rgb.copy()
    out = leds.limit_current(rgb, 0.3, MA, IDLE)
    assert np.array_equal(rgb, before) and out is not rgb


def test_limit_idle_alone_over_cap_gives_black():
    rgb = np.full((300, 3), 255, np.uint8)  # idle alone is 0.3 A
    out = leds.limit_current(rgb, 0.2, MA, IDLE)
    assert out.shape == (300, 3) and out.dtype == np.uint8 and not out.any()


# --- effects --------------------------------------------------------------------------


def test_solid():
    out = effects.solid(7, (10, 20, 30))
    assert out.shape == (7, 3) and out.dtype == np.uint8
    assert (out == [10, 20, 30]).all()


def _segments(count: int, bands: int):
    return [(b * count // bands, (b + 1) * count // bands) for b in range(bands)]


@pytest.mark.parametrize("count, bands", [(8, 4), (10, 4), (7, 3), (300, 7), (5, 5)])
def test_spectrum_segment_boundaries(count, bands):
    levels = np.ones(bands)
    out = effects.spectrum(levels, count)
    assert out.shape == (count, 3) and out.dtype == np.uint8
    segs = _segments(count, bands)
    for lo, hi in segs:
        assert hi > lo and (out[lo:hi] == out[lo]).all()  # one colour per segment
    firsts = [tuple(out[lo]) for lo, _ in segs]
    assert len(set(firsts)) == bands  # neighbouring bands have different hues
    for (_, hi), (lo2, _) in zip(segs, segs[1:], strict=False):
        assert hi == lo2  # no gap and no overlap


def test_spectrum_hue_and_value():
    levels = np.array([1.0, 0.0, 1.0, 0.5])
    out = effects.spectrum(levels, 8)
    assert tuple(out[0]) == (255, 0, 0)  # band 0: hue 0, full value
    assert not out[2:4].any()  # level 0 is dark
    assert out[6:8].max() in (127, 128)  # level 0.5 halves the value
    assert tuple(out[4]) == tuple(leds.hsv_to_rgb(2 / 4 * 0.75, 1, 1)[0])


def test_spectrum_clips_levels():
    a = effects.spectrum(np.array([2.0, -1.0]), 4)
    b = effects.spectrum(np.array([1.0, 0.0]), 4)
    assert np.array_equal(a, b)


def test_spotlight_peaks_at_the_nearest_led():
    xy = leds.led_positions([(0, 0), (4, 0)], 41)  # 0.1 m apart
    out = effects.spotlight(xy, (1.04, 0.0), 0.3, (255, 200, 100), (0, 0, 20))
    assert out.shape == (41, 3) and out.dtype == np.uint8
    assert int(np.argmax(out.sum(axis=1))) == 10
    assert (out.sum(axis=1)[10] > out.sum(axis=1)[9]) and (
        out.sum(axis=1)[10] > out.sum(axis=1)[11]
    )


def test_spotlight_far_leds_are_the_background_and_width_is_a_sigma():
    xy = leds.led_positions([(0, 0), (4, 0)], 41)
    bg = (0, 0, 20)
    out = effects.spotlight(xy, (0.0, 0.0), 0.3, (255, 255, 255), bg)
    assert (out[-1] == bg).all() and (out[30] == bg).all()
    assert tuple(out[0]) == (255, 255, 255)  # d = 0 gives the full colour
    # d = width (LED 3, 0.3 m) gives background + (colour - background) * exp(-1/2)
    want = np.round(np.array(bg) + (np.array([255, 255, 255]) - bg) * np.exp(-0.5))
    assert np.abs(out[3].astype(int) - want).max() <= 1


def test_spotlight_off_the_line_dims_everything():
    xy = leds.led_positions([(0, 0), (4, 0)], 41)
    near = effects.spotlight(xy, (2.0, 0.0), 0.3, (255, 255, 255), (0, 0, 0))
    off = effects.spotlight(xy, (2.0, 1.0), 0.3, (255, 255, 255), (0, 0, 0))
    assert off.max() < near.max()


def test_breathe_min_and_max():
    col = (200, 100, 0)
    lo = effects.breathe(5, 0.0, col, period_s=4.0)
    hi = effects.breathe(5, 2.0, col, period_s=4.0)
    assert lo.shape == (5, 3) and lo.dtype == np.uint8
    assert (hi == col).all()
    assert np.abs(lo.astype(int) - np.array([20, 10, 0])).max() <= 1  # 0.1 of the colour


def test_breathe_stays_between_min_and_max_and_is_periodic():
    col = (200, 100, 50)
    ts = np.linspace(0, 8, 81)
    vals = np.array([effects.breathe(1, t, col)[0, 0] for t in ts], int)
    assert vals.min() >= 19 and vals.max() <= 200
    assert vals.argmax() in (20, 60) or vals.max() == 200
    assert np.array_equal(effects.breathe(3, 1.3, col), effects.breathe(3, 5.3, col))


def test_flash_zero_is_identity_and_one_moves_toward_white():
    rgb = np.array([[0, 100, 255], [50, 50, 50]], np.uint8)
    before = rgb.copy()
    same = effects.flash(rgb, 0.0)
    assert np.array_equal(same, rgb) and same is not rgb
    full = effects.flash(rgb, 1.0)
    assert np.abs(full.astype(int) - np.round(rgb + (255 - rgb) * 0.6)).max() <= 1
    assert full[0, 0] == 153 and full[0, 2] == 255
    assert np.array_equal(rgb, before)  # input untouched
    assert full.dtype == np.uint8


def test_flash_strength_is_clipped_and_monotone():
    rgb = np.full((3, 3), 40, np.uint8)
    assert np.array_equal(effects.flash(rgb, 7.0), effects.flash(rgb, 1.0))
    assert np.array_equal(effects.flash(rgb, -3.0), rgb)
    assert effects.flash(rgb, 0.3)[0, 0] < effects.flash(rgb, 0.6)[0, 0]
