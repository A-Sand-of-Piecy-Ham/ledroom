"""M5: bearings to a room position, and smoothing."""

import numpy as np
import pytest

from ledroom import sim
from ledroom.locate import Tracker, intersect, world_bearing

# --- world_bearing --------------------------------------------------------------------


def test_world_bearing_known_values():
    assert world_bearing(0.0, 90.0) == pytest.approx(90.0)
    assert world_bearing(30.0, 90.0) == pytest.approx(60.0)
    assert world_bearing(-30.0, 90.0) == pytest.approx(120.0)
    assert world_bearing(90.0, 0.0) == pytest.approx(-90.0)
    assert world_bearing(-90.0, 0.0) == pytest.approx(90.0)


def test_world_bearing_wraps_into_half_open_range():
    assert world_bearing(-30.0, 170.0) == pytest.approx(-160.0)  # 200 wraps
    assert world_bearing(30.0, -170.0) == pytest.approx(160.0)  # -200 wraps
    assert world_bearing(0.0, 180.0) == pytest.approx(180.0)  # +180, not -180
    assert world_bearing(0.0, -180.0) == pytest.approx(180.0)


def test_world_bearing_inverts_sim_bearing_from():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a, s = rng.uniform(-5, 5, 2), rng.uniform(-5, 5, 2)
        facing = rng.uniform(-180, 180)
        th = sim.bearing_from(a, facing, s)
        want = np.degrees(np.arctan2(s[1] - a[1], s[0] - a[0]))
        got = world_bearing(th, facing)
        assert -180 < got <= 180
        assert abs((got - want + 180) % 360 - 180) < 1e-9


# --- intersect ------------------------------------------------------------------------


def ray_to(src, pos):
    return float(np.degrees(np.arctan2(src[1] - pos[1], src[0] - pos[0])))


def test_two_perpendicular_walls_give_the_exact_point():
    pos = np.array([[0.0, 2.0], [2.5, 0.0]])
    # (Sources near the line through both arrays are left out: their rays are nearly
    # parallel as lines, which intersect rightly rejects.)
    for src in [(3.0, 3.0), (1.5, 2.5), (4.0, 0.5), (0.5, 3.5)]:
        b = [ray_to(src, p) for p in pos]
        out = intersect(pos, b)
        assert out is not None and out.shape == (2,)
        assert np.allclose(out, src, atol=1e-6)


def test_exactly_perpendicular_rays():
    out = intersect([(0, 0), (4, 4)], [0.0, -90.0])
    assert np.allclose(out, (4, 0), atol=1e-9)


def test_parallel_rays_give_none():
    assert intersect([(0, 0), (0, 3)], [0.0, 0.0]) is None
    assert intersect([(0, 0), (0, 3)], [10.0, 190.0]) is None  # parallel as lines
    assert intersect([(0, 0), (0, 3)], [10.0, 20.0]) is None  # 10 degrees < 15


def test_min_angle_is_a_parameter():
    pos = [(0, 0), (0, 3)]
    b = [20.0, 10.0]  # the lines cross far ahead of both arrays, at x = 15.99
    assert intersect(pos, b) is None
    out = intersect(pos, b, min_angle_deg=5.0)
    assert out is not None and np.allclose(out, (15.99, 5.82), atol=0.05)


def test_point_behind_an_array_gives_none():
    # The lines cross at (4, 0): in front of array B at (4, 4)... but A points away from it.
    assert intersect([(0, 0), (4, 4)], [180.0, -90.0]) is None
    assert intersect([(0, 0), (4, 4)], [0.0, 90.0]) is None  # B points away


def test_fewer_than_two_rays_gives_none():
    assert intersect(np.zeros((0, 2)), np.zeros(0)) is None
    assert intersect([(1.0, 1.0)], [30.0]) is None


def sum_sq(point, positions, bearings):
    total = 0.0
    for p, b in zip(positions, bearings, strict=False):
        d = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))])
        r = np.asarray(point) - p
        total += float((r[0] * d[1] - r[1] * d[0]) ** 2)  # squared perpendicular distance
    return total


def test_three_rays_through_one_point():
    pos = np.array([[0.0, 2.0], [2.5, 0.0], [5.0, 3.0]])
    src = (2.0, 2.5)
    out = intersect(pos, [ray_to(src, p) for p in pos])
    assert np.allclose(out, src, atol=1e-6)


def test_three_inconsistent_rays_give_the_least_squares_point():
    pos = np.array([[0.0, 2.0], [2.5, 0.0], [5.0, 3.0]])
    src = (2.0, 2.5)
    b = [ray_to(src, p) for p in pos]
    b[1] += 6.0  # one array is off by 6 degrees
    out = intersect(pos, b)
    assert out is not None and np.linalg.norm(out - src) < 0.8
    best = sum_sq(out, pos, b)
    for d in [(0.05, 0), (-0.05, 0), (0, 0.05), (0, -0.05), (0.03, 0.03)]:
        assert sum_sq(out + d, pos, b) > best


# --- Tracker --------------------------------------------------------------------------


def test_tracker_first_fix_is_taken_as_is():
    tr = Tracker()
    out = tr.update(np.array([1.0, 2.0]), 0.0)
    assert np.allclose(out, [1.0, 2.0])


def test_tracker_smooths_toward_new_fixes():
    tr = Tracker(alpha=0.4)
    tr.update(np.array([0.0, 0.0]), 0.0)
    assert np.allclose(tr.update(np.array([10.0, 5.0]), 0.1), [4.0, 2.0])
    assert np.allclose(tr.update(np.array([10.0, 5.0]), 0.2), [6.4, 3.2])


def test_tracker_converges_and_reduces_jitter():
    rng = np.random.default_rng(0)
    tr = Tracker(alpha=0.4)
    raw, smooth = [], []
    for k in range(100):
        fix = np.array([3.0, 2.0]) + rng.normal(0, 0.2, 2)
        raw.append(fix)
        smooth.append(tr.update(fix, k * 0.05))
    assert np.std(np.array(smooth)[20:], axis=0).max() < np.std(np.array(raw)[20:], axis=0).min()
    assert np.allclose(np.mean(smooth[20:], axis=0), [3.0, 2.0], atol=0.1)


def test_tracker_holds_through_a_gap_then_drops():
    tr = Tracker(alpha=0.4, hold_s=1.5)
    assert tr.update(None, 0.0) is None  # nothing yet
    tr.update(np.array([1.0, 1.0]), 10.0)
    assert np.allclose(tr.update(None, 10.5), [1.0, 1.0])
    assert np.allclose(tr.update(None, 11.5), [1.0, 1.0])  # exactly hold_s: still held
    assert tr.update(None, 11.6) is None
    assert tr.update(None, 12.0) is None


def test_tracker_hold_counts_from_the_last_fix():
    tr = Tracker(alpha=0.4, hold_s=1.5)
    tr.update(np.array([1.0, 1.0]), 0.0)
    tr.update(None, 1.0)
    tr.update(np.array([1.0, 1.0]), 2.0)  # a fix refreshes the hold
    assert tr.update(None, 3.4) is not None
    assert tr.update(None, 3.6) is None


def test_tracker_restarts_afresh_after_losing_the_target():
    tr = Tracker(alpha=0.4, hold_s=1.0)
    tr.update(np.array([0.0, 0.0]), 0.0)
    assert tr.update(None, 5.0) is None
    assert np.allclose(tr.update(np.array([8.0, 8.0]), 6.0), [8.0, 8.0])  # not blended
