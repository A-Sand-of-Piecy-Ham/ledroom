"""M11: camera calibration of LED positions, on synthetic frames and tracks."""

import dataclasses

import numpy as np
import pytest

from ledroom import calib, leds
from ledroom.app import App
from ledroom.config import Config

H, W = 120, 160


def blob(u, v, peak, sigma=1.5):
    yy, xx = np.mgrid[0:H, 0:W]
    return peak * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * sigma**2))


def frames(rng, *spots):
    off = 20 + rng.normal(0, 2, (H, W))
    on = off + rng.normal(0, 2, (H, W))
    for u, v, p in spots:
        on = on + blob(u, v, p)
    return np.clip(on, 0, 255), np.clip(off, 0, 255)


# --- led_centroid ----------------------------------------------------------------------


def test_centroid_subpixel():
    rng = np.random.default_rng(1)
    on, off = frames(rng, (40.3, 75.6, 150))
    u, v = calib.led_centroid(on, off)
    assert abs(u - 40.3) < 0.3 and abs(v - 75.6) < 0.3


def test_centroid_ignores_a_dimmer_spot_elsewhere():
    rng = np.random.default_rng(2)
    on, off = frames(rng, (40.0, 30.0, 150), (120.0, 90.0, 100))
    u, v = calib.led_centroid(on, off)
    assert abs(u - 40.0) < 0.3 and abs(v - 30.0) < 0.3


def test_centroid_not_seen():
    rng = np.random.default_rng(3)
    on, off = frames(rng, (40.0, 30.0, 15))
    assert calib.led_centroid(on, off, min_contrast=30.0) is None


def test_centroid_accepts_colour_uint8():
    rng = np.random.default_rng(4)
    on, off = frames(rng, (80.0, 60.0, 200))
    on3 = np.repeat(on[:, :, None], 3, axis=2).astype(np.uint8)
    off3 = np.repeat(off[:, :, None], 3, axis=2).astype(np.uint8)
    u, v = calib.led_centroid(on3, off3)
    assert abs(u - 80.0) < 0.5 and abs(v - 60.0) < 0.5


# --- find_corners ----------------------------------------------------------------------


def track(n=300, corners=(100, 200), noise=0.3, seed=0):
    """An image track along three straight runs with turns at `corners`."""
    pts = np.array([[10.0, 100.0], [110.0, 100.0], [110.0, 20.0], [20.0, 20.0]])
    anchors = [0, *corners, n - 1]
    uv = np.zeros((n, 2))
    for k in range(3):
        a, b = anchors[k], anchors[k + 1]
        s = np.linspace(0, 1, b - a + 1)[:, None]
        uv[a : b + 1] = pts[k] + s * (pts[k + 1] - pts[k])
    return uv + np.random.default_rng(seed).normal(0, noise, uv.shape)


def test_corners_found():
    got = calib.find_corners(track(), 2)
    assert len(got) == 2 and abs(got[0] - 100) <= 3 and abs(got[1] - 200) <= 3


def test_corners_survive_missing_leds():
    uv = track(corners=(90, 210))
    uv[40:70] = np.nan  # hidden behind furniture
    uv[150:160] = np.nan
    uv[:5] = np.nan
    got = calib.find_corners(uv, 2)
    assert abs(got[0] - 90) <= 3 and abs(got[1] - 210) <= 3


def test_corners_none_requested_and_too_few_seen():
    assert calib.find_corners(track(), 0) == []
    uv = np.full((50, 2), np.nan)
    uv[3] = (1.0, 2.0)
    with pytest.raises(ValueError):
        calib.find_corners(uv, 1)


def test_corners_are_separated():
    got = calib.find_corners(track(), 2, smooth=5)
    assert got == sorted(got) and got[1] - got[0] > 10


# --- positions_from_corners ------------------------------------------------------------

PATH = ((0.0, 0.0), (5.0, 0.0), (5.0, 4.0))


def test_positions_anchor_and_interpolate():
    xy = calib.positions_from_corners(PATH, 11, [5])
    assert xy.shape == (11, 2)
    assert np.allclose(xy[0], (0, 0)) and np.allclose(xy[5], (5, 0)) and np.allclose(xy[10], (5, 4))
    assert np.allclose(xy[2], (2, 0))
    assert np.allclose(xy[8], (5, 2.4))


def test_positions_uneven_corner_differs_from_even_spacing():
    xy = calib.positions_from_corners(PATH, 10, [3])
    even = leds.led_positions(PATH, 10)
    assert np.allclose(xy[3], (5, 0)) and not np.allclose(xy, even)


def test_positions_two_point_path_is_even_spacing():
    xy = calib.positions_from_corners(((0.0, 0.0), (3.0, 0.0)), 4, [])
    assert np.allclose(xy, leds.led_positions(((0.0, 0.0), (3.0, 0.0)), 4))


PATH4 = (*PATH, (0.0, 4.0))


@pytest.mark.parametrize(
    "path, corners",
    [(PATH, []), (PATH, [5, 6]), (PATH, [0]), (PATH, [10]), (PATH4, [7, 3]), (PATH4, [4, 4])],
)
def test_positions_bad_corners(path, corners):
    with pytest.raises(ValueError):
        calib.positions_from_corners(path, 11, corners)


# --- save_map / load_map and App --------------------------------------------------------


def test_map_round_trip(tmp_path):
    xy = np.array([[0.0, 0.5], [1.25, 2.0], [3.0, 4.0]])
    uv = np.array([[1.0, 2.0], [np.nan, np.nan], [5.0, 6.0]])
    p = tmp_path / "map.json"
    calib.save_map(p, xy, uv)
    assert np.allclose(calib.load_map(p, 3), xy)
    with pytest.raises(ValueError):
        calib.load_map(p, 4)
    calib.save_map(p, xy)
    assert np.allclose(calib.load_map(p, 3), xy)


def test_load_map_missing_file(tmp_path):
    with pytest.raises(OSError):
        calib.load_map(tmp_path / "none.json", 3)


def test_app_uses_the_map(tmp_path, base_config):
    n = base_config.leds.count
    xy = np.stack([np.linspace(1, 2, n), np.full(n, 0.5)], axis=1)
    p = tmp_path / "map.json"
    calib.save_map(p, xy)
    cfg = dataclasses.replace(base_config, leds=dataclasses.replace(base_config.leds, map=str(p)))
    assert np.allclose(App(cfg, {}, None).led_xy, xy)
    assert np.allclose(
        App(base_config, {}, None).led_xy,
        leds.led_positions(base_config.leds.path, n),
    )


@pytest.fixture
def base_config() -> Config:
    from ledroom.config import LedConfig

    return Config(arrays=(), leds=LedConfig(host="127.0.0.1", count=20, path=PATH))
