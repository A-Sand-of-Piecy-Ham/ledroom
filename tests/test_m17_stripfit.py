"""M17: LED strip room positions from a camera view, on a synthetic camera and strip."""

import numpy as np
import pytest

from ledroom import leds, stripfit
from ledroom.camcal import Marker
from ledroom.stripfit import StripModel, Wall

# The owner's room (survey 2026-12-13): wall A is marker 8's face (x ~ 0.339, facing +x),
# wall B is y = MAX_Y (marker 1's wall, facing -y). The strip runs between their heights.
WALL_A = Wall((0.339, 1.6, 2.581), (1.0, 0.0, 0.0))
WALL_B = Wall((0.0, 4.4755, 0.0), (0.0, -1.0, 0.0))
Z_RANGE = (2.1665, 2.581)
COUNT = 300
K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])


def look_at(cam, target):
    """(R, t) room->camera for a zero-roll camera at cam looking at target."""
    cam, target = np.asarray(cam, float), np.asarray(target, float)
    f = target - cam
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    R = np.array([right, down, f])
    return R, -R @ cam


# Camera in the room's far half, looking at the corner, so both walls are in view.
R, T = look_at((2.6, 1.2, 1.4), (1.0, 4.2, 2.3))


def model(z=2.35, i_corner=110.4, pitch=1 / 60, first="a"):
    return StripModel(WALL_A, WALL_B, z, i_corner, pitch, first)


# --- geometry ------------------------------------------------------------------------


def test_wall_from_marker_uses_center_and_yaw():
    m = Marker(8, (0.3387, 1.6092, 2.581), "wall", 358.88)
    w = stripfit.wall_from_marker(m)
    assert np.allclose(w.point, m.center)
    yaw = np.radians(358.88)
    assert np.allclose(w.inward, (np.cos(yaw), np.sin(yaw), 0.0))


def test_wall_from_marker_refuses_a_floor_marker():
    with pytest.raises(ValueError):
        stripfit.wall_from_marker(Marker(3, (1.0, 1.0, 0.0), "floor", 0.0))


def test_corner_is_on_both_walls_at_height():
    c = stripfit.corner(WALL_A, WALL_B, 2.3)
    assert np.allclose(c, (0.339, 4.4755, 2.3))


def test_corner_of_parallel_walls_raises():
    with pytest.raises(ValueError):
        stripfit.corner(WALL_A, Wall((3.8, 0.0, 0.0), (-1.0, 0.0, 0.0)), 2.3)


def test_along_points_away_from_the_other_wall():
    a = stripfit.along(WALL_A, WALL_B)
    b = stripfit.along(WALL_B, WALL_A)
    assert np.allclose(a, (0.0, -1.0, 0.0))
    assert np.allclose(b, (1.0, 0.0, 0.0))


@pytest.mark.parametrize("first", ["a", "b"])
def test_strip_points_keep_pitch_height_and_walls(first):
    m = model(first=first)
    p = stripfit.strip_points(m, COUNT)
    assert p.shape == (COUNT, 3)
    assert np.allclose(p[:, 2], m.z)
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    k = int(np.floor(m.i_corner))  # the step from LED k to k+1 crosses the corner
    assert np.allclose(np.delete(steps, k), m.pitch)
    on_first, on_second = (WALL_A, WALL_B) if first == "a" else (WALL_B, WALL_A)
    for idx, wall in ((np.arange(0, k + 1), on_first), (np.arange(k + 1, COUNT), on_second)):
        d = (p[idx] - np.asarray(wall.point)) @ np.asarray(wall.inward)
        assert np.allclose(d, 0.0, atol=1e-9)


def test_strip_points_rejects_unknown_first():
    with pytest.raises(ValueError):
        stripfit.strip_points(model(first="c"), COUNT)


@pytest.mark.parametrize("i_corner", [110.4, -20.0, 400.0])
def test_strip_path_feeds_led_positions(i_corner):
    m = model(i_corner=i_corner)
    path = stripfit.strip_path(m, COUNT)
    assert len(path) == (3 if 0 < i_corner < COUNT - 1 else 2)
    got = leds.led_positions(path, COUNT)
    assert np.allclose(got, stripfit.strip_points(m, COUNT)[:, :2], atol=1e-9)


def test_project_pinhole_and_behind_camera():
    cam = -R.T @ T
    ahead = cam + 2.0 * R[2]  # on the optical axis
    behind = cam - 2.0 * R[2]
    uv = stripfit.project(np.array([ahead, behind]), R, T, K, None)
    assert np.allclose(uv[0], (320.0, 240.0))
    assert np.isnan(uv[1]).all()


def test_project_applies_radial_distortion():
    cam = -R.T @ T
    p = cam + 2.0 * R[2] + 0.5 * R[0]  # x_n = 0.25, y_n = 0
    k1 = -0.2
    uv = stripfit.project(p[None], R, T, K, np.array([k1, 0.0, 0.0, 0.0, 0.0]))
    assert np.allclose(uv[0], (320.0 + 520.0 * 0.25 * (1 + k1 * 0.25**2), 240.0))


# --- the fit -------------------------------------------------------------------------


def observe(m, rng=None, noise_px=0.0, missing=0.0, outliers=0):
    uv = stripfit.project(stripfit.strip_points(m, COUNT), R, T, K, None)
    assert not np.isnan(uv).any(), "synthetic camera must see the whole strip"
    if rng is None:
        return uv, np.array([], int)
    uv = uv + rng.normal(0.0, noise_px, uv.shape)
    bad = rng.choice(COUNT, outliers, replace=False)
    uv[bad] += rng.uniform(40.0, 120.0, (outliers, 2)) * rng.choice([-1, 1], (outliers, 2))
    rest = np.setdiff1d(np.arange(COUNT), bad)
    uv[rng.choice(rest, int(missing * COUNT), replace=False)] = np.nan
    return uv, bad


@pytest.mark.parametrize("first", ["a", "b"])
@pytest.mark.parametrize("fixed_pitch", [True, False])
def test_fit_recovers_the_model_noise_free(first, fixed_pitch):
    truth = model(first=first)
    uv, _ = observe(truth)
    fit = stripfit.fit_strip(
        uv, R, T, K, None, WALL_A, WALL_B, Z_RANGE, pitch=truth.pitch if fixed_pitch else None
    )
    assert fit.model.first == first
    assert abs(fit.model.z - truth.z) < 0.002
    assert abs(fit.model.i_corner - truth.i_corner) < 0.1
    assert abs(fit.model.pitch - truth.pitch) < 0.0002
    assert fit.rms_px < 0.5
    assert fit.n_seen == fit.n_used == COUNT


def test_fit_survives_noise_gaps_and_outliers():
    rng = np.random.default_rng(17)
    truth = model(z=2.21, i_corner=180.7, pitch=0.0182, first="b")
    uv, bad = observe(truth, rng, noise_px=1.0, missing=0.4, outliers=10)
    fit = stripfit.fit_strip(uv, R, T, K, None, WALL_A, WALL_B, Z_RANGE)
    assert fit.model.first == "b"
    assert abs(fit.model.z - truth.z) < 0.01
    assert abs(fit.model.i_corner - truth.i_corner) < 1.0
    assert abs(fit.model.pitch - truth.pitch) < 0.0005
    assert fit.n_seen == COUNT - int(0.4 * COUNT)
    assert (~fit.inliers[bad]).sum() >= 8
    assert fit.rms_px < 2.0
    placed = stripfit.strip_points(fit.model, COUNT)
    assert np.abs(placed - stripfit.strip_points(truth, COUNT)).max() < 0.03


def test_fit_with_the_strip_on_one_wall_only():
    truth = model(i_corner=-15.0)  # every LED on wall B
    uv, _ = observe(truth)
    fit = stripfit.fit_strip(uv, R, T, K, None, WALL_A, WALL_B, Z_RANGE)
    placed = stripfit.strip_points(fit.model, COUNT)
    assert np.abs(placed - stripfit.strip_points(truth, COUNT)).max() < 0.01


def test_fit_needs_enough_leds():
    uv, _ = observe(model())
    uv[stripfit.MIN_SEEN - 1 :] = np.nan
    with pytest.raises(ValueError):
        stripfit.fit_strip(uv, R, T, K, None, WALL_A, WALL_B, Z_RANGE)


# --- the App gives the strip to another program ---------------------------------------


def test_external_mode_exists():
    from ledroom.app import MODES

    assert "external" in MODES
