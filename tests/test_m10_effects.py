"""M10: test effects (rainbow, chase, vu) and their modes."""

import numpy as np
import pytest

from ledroom import effects
from ledroom.app import MODES, render


def _ok(rgb, n):
    assert rgb.shape == (n, 3) and rgb.dtype == np.uint8


# --- rainbow ---------------------------------------------------------------------------


def test_rainbow_start_is_red_and_hues_cover_the_strip():
    rgb = effects.rainbow(100, 0.0)
    _ok(rgb, 100)
    assert tuple(rgb[0]) == (255, 0, 0)
    # one full cycle: a third of the way along is green, two thirds blue
    assert int(np.argmax(rgb[33])) == 1 and int(np.argmax(rgb[67])) == 2
    assert np.all(rgb.max(axis=1) == 255)  # saturation 1, value 1


def test_rainbow_moves_toward_higher_indices():
    # count 100, speed 0.1 Hz, 1 cycle: dt = 1 s moves the pattern 10 LEDs
    a = effects.rainbow(100, 2.0)
    b = effects.rainbow(100, 3.0)
    assert np.array_equal(b[10:], a[:90])


def test_rainbow_cycles_repeat():
    rgb = effects.rainbow(120, 0.5, cycles=2.0)
    assert np.array_equal(rgb[:60], rgb[60:])


# --- chase -----------------------------------------------------------------------------


def test_chase_head_and_tail_at_t0_wraps_backward():
    rgb = effects.chase(100, 0.0, length=10, color=(200, 100, 0))
    _ok(rgb, 100)
    assert tuple(rgb[0]) == (200, 100, 0)
    assert tuple(rgb[99]) == (180, 90, 0)  # k = 1: 0.9 of the colour
    assert tuple(rgb[91]) == (20, 10, 0)  # k = 9: 0.1
    assert not rgb[1:91].any()


def test_chase_head_position_and_direction():
    a = effects.chase(100, 1.0, speed_leds_s=30.0)  # head 30
    assert tuple(a[30]) == (255, 255, 255) and not a[31:].any()
    assert np.count_nonzero(a.any(axis=1)) == 10
    b = effects.chase(100, 2.0, speed_leds_s=30.0)  # head 60
    assert np.array_equal(b[51:61], a[21:31])


def test_chase_head_wraps_at_the_end():
    rgb = effects.chase(50, 2.0, speed_leds_s=30.0, length=5)  # 60 mod 50 = 10
    assert tuple(rgb[10]) == (255, 255, 255) and np.count_nonzero(rgb.any(axis=1)) == 5


# --- vu --------------------------------------------------------------------------------


def test_vu_empty_full_and_clipped():
    assert not effects.vu(10, 0.0).any()
    full = effects.vu(10, 1.0)
    _ok(full, 10)
    assert tuple(full[0]) == (0, 255, 0) and tuple(full[9]) == (255, 0, 0)
    assert np.array_equal(effects.vu(10, 3.0), full)
    assert not effects.vu(10, -1.0).any()


def test_vu_half_lights_the_first_half_on_the_full_gradient():
    half = effects.vu(10, 0.5)
    assert np.all(half[:5].any(axis=1)) and not half[5:].any()
    assert np.array_equal(half[:5], effects.vu(10, 1.0)[:5])


def test_vu_single_led():
    assert tuple(effects.vu(1, 1.0)[0]) == (0, 255, 0)


# --- modes -----------------------------------------------------------------------------


def test_test_modes_are_listed():
    for m in ("rainbow", "chase", "vu"):
        assert m in MODES


def _xy(n):
    return np.stack([np.linspace(0, 5, n), np.zeros(n)], axis=1)


@pytest.mark.parametrize("mode", ["rainbow", "chase"])
def test_render_dumb_modes_match_effects(mode):
    n, t = 60, 1.7
    out = render(mode, t, [0.2] * 7, 0.0, None, _xy(n))
    assert np.array_equal(out, getattr(effects, mode)(n, t))


def test_render_vu_uses_mean_level_then_flash():
    n = 60
    levels = [0.2, 0.4, 0.6, 0.8, 0.0, 0.0, 0.8]  # mean 0.4
    out = render("vu", 0.0, levels, 0.5, None, _xy(n))
    assert np.array_equal(out, effects.flash(effects.vu(n, 0.4), 0.5))
