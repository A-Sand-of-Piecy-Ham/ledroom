"""M18: Gray-code LED identification and the multi-view strip fit, on synthetic data."""

import numpy as np
import pytest
from test_m17_stripfit import COUNT, WALL_A, WALL_B, Z_RANGE, K, R, T, look_at

from ledroom import graycode, stripfit
from ledroom.stripfit import StripModel

H, W = 480, 640


def test_gray_round_trip():
    n = np.arange(0, 5000)
    assert np.array_equal(graycode.from_gray(graycode.gray(n)), n)
    assert graycode.from_gray(graycode.gray(37)) == 37
    g = graycode.gray(n)
    assert np.all(np.bitwise_count(g[1:] ^ g[:-1]) == 1)  # neighbours differ in one bit


@pytest.mark.parametrize("count", [1, 2, 7, 8, 300])
def test_masks_light_every_led_once_per_pair(count):
    m = graycode.gray_masks(count)
    assert m.shape == (graycode.bit_count(count), count)
    assert np.all(m | ~m)  # a pattern and its inverse partition the strip
    assert np.all(m.any(axis=0))  # no LED is dark in every pattern
    assert np.all((m ^ ~m).all(axis=0))  # lit in exactly one of each pair


def blob_frames(uv, masks, sigma=2.0, noise=2.0, seed=0, amp=120.0):
    """Pattern and inverse images: a Gaussian blob per lit LED, plus noise."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:H, 0:W]
    ok = (
        ~np.isnan(uv).any(axis=1)
        & (uv[:, 0] > 0)
        & (uv[:, 0] < W)
        & (uv[:, 1] > 0)
        & (uv[:, 1] < H)
    )
    blobs = np.zeros((len(uv), H, W), np.float32)
    for i in np.nonzero(ok)[0]:
        blobs[i] = amp * np.exp(-((xs - uv[i, 0]) ** 2 + (ys - uv[i, 1]) ** 2) / (2 * sigma**2))
    pats, invs = [], []
    for mask in masks:
        pats.append(blobs[mask].sum(axis=0) + rng.normal(10, noise, (H, W)))
        invs.append(blobs[~mask].sum(axis=0) + rng.normal(10, noise, (H, W)))
    return pats, invs


def test_decode_on_overlapping_blobs():
    count = 60
    m = StripModel(WALL_A, WALL_B, 2.35, 25.4, 1 / 60, "a")
    uv = stripfit.project(stripfit.strip_points(m, count), R, T, K, None)
    pitch_px = np.median(np.linalg.norm(np.diff(uv, axis=0), axis=1))
    assert pitch_px < 2.5  # pitch under 2 px, blob sigma 2: every neighbor overlaps
    pats, invs = blob_frames(uv, graycode.gray_masks(count))
    got = graycode.decode_gray(pats, invs, count)
    err = np.linalg.norm(got - uv, axis=1)
    seen = ~np.isnan(got).any(axis=1)
    assert seen.sum() >= 0.9 * count
    assert np.mean(err[seen] < 1.0) >= 0.9


def test_decode_needs_matching_frame_counts():
    with pytest.raises(ValueError):
        graycode.decode_gray([np.zeros((4, 4))], [np.zeros((4, 4))], 300)


def test_pose_shift():
    r = np.array([0.1, -0.2, 0.05])
    t = np.array([0.3, 0.2, 2.0])
    assert graycode.pose_shift(r, t, r, t) == pytest.approx((0.0, 0.0), abs=1e-9)
    dm, dd = graycode.pose_shift(r, t, r + [0, 0, np.radians(1.0)], t)
    assert dd > 0.5 and dm >= 0.0


def test_two_partial_views_fit_what_one_cannot():
    truth = StripModel(WALL_A, WALL_B, 2.35, 110.4, 1 / 60, "a")
    pts = stripfit.strip_points(truth, COUNT)
    views = []
    for cam, target, lo, hi in (
        ((2.6, 1.2, 1.4), (0.34, 2.5, 2.3), 0, 180),
        ((2.4, 1.0, 1.4), (1.5, 4.4, 2.3), 100, 300),
    ):
        Rv, tv = look_at(cam, target)
        uv = stripfit.project(pts, Rv, tv, K, None)
        keep = np.zeros(COUNT, bool)
        keep[lo:hi] = True
        keep &= (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
        uv[~keep] = np.nan
        assert 0.3 * COUNT < keep.sum() < 0.8 * COUNT
        views.append((uv, Rv, tv))
    fit = stripfit.fit_strip_views(views, K, None, WALL_A, WALL_B, Z_RANGE)
    assert fit.model.first == "a"
    assert fit.model.z == pytest.approx(truth.z, abs=0.005)
    assert fit.model.i_corner == pytest.approx(truth.i_corner, abs=0.5)
    assert fit.model.pitch == pytest.approx(truth.pitch, rel=0.01)
    assert fit.rms_px < 0.5
    assert fit.n_seen > max(np.sum(~np.isnan(v[0]).any(axis=1)) for v in views)
    assert all(r < 0.5 for r in stripfit.view_rms(fit.model, views, K, None))
