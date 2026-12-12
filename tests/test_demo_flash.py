"""Onset flash envelope and layer composition in app.py (demo hardening, 2026-12-12)."""

import numpy as np

from ledroom import app, effects


def test_envelope_decays_over_frames():
    env = [app._flash_envelope(0.8, 1.0, 1.0 + k * 0.025) for k in range(12)]
    assert env[0] == 0.8
    assert all(a > b for a, b in zip(env, env[1:], strict=False))
    assert env[-1] < 0.2 * env[0]  # ~0.3 s later it has mostly gone
    assert app._flash_envelope(0.8, 1.0, 0.5) == 0.0  # before the onset


def test_envelope_clips_strength():
    assert app._flash_envelope(5.0, 0.0, 0.0) == 1.0
    assert app._flash_envelope(-1.0, 0.0, 0.0) == 0.0


def test_flash_shows_over_a_fully_lit_red_bar():
    red = np.tile(np.array([255, 0, 0], np.uint8), (10, 1))
    old = effects.flash(red, 0.8)  # the single-frame blend it replaces
    white = np.full_like(red, 255)
    new = app._composite([(red, 1.0), (white, app._flash_envelope(0.8, 0.0, 0.0))])
    assert new[:, 1].min() >= 200 > old[:, 1].max()  # replace blend beats the old 0.6 blend
    assert not np.array_equal(new, red)


def test_composite_without_flash_is_identity_and_order_matters():
    base = np.full((4, 3), 100, np.uint8)
    assert np.array_equal(app._composite([(base, 1.0)]), base)
    black = np.zeros_like(base)
    white = np.full_like(base, 255)
    top_white = app._composite([(base, 1.0), (black, 0.5), (white, 1.0)])
    assert (top_white == 255).all()
