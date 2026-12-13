"""Survey accuracy tooling: plane-fit depth, depth bias, held-out checks, cross-validation,
ruler checks, the offline re-solve, repeatability, depth-noise helpers and track error bars.

New file: the frozen tests/test_survey.py is untouched; its synthetic room is reused.
"""

from __future__ import annotations

import importlib.util
import json
from importlib.machinery import SourceFileLoader
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import test_survey as ts  # noqa: E402

from ledroom import camcal, survey  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
K = np.array([[525.0, 0, 320], [0, 525.0, 240], [0, 0, 1]])


def load_script(name: str):
    path = ROOT / "scripts" / name
    loader = SourceFileLoader(name.replace("-", "_"), str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def plane_image(n, c, shape=(480, 640), noise=0.0, seed=0):
    """Registered-depth image (uint16 mm) of the plane n . X = c seen from a pinhole camera."""
    h, w = shape
    ys, xs = np.mgrid[0:h, 0:w]
    ray = np.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], np.ones_like(xs, float)])
    z = c / np.tensordot(n, ray, axes=1)
    noisy = z + np.random.default_rng(seed).normal(0, noise, z.shape)
    return np.round(noisy * 1000).astype(np.uint16), z


# --- 1. plane-fit depth ---------------------------------------------------------------------


def test_plane_fit_depth_beats_noise_and_outliers():
    n = np.array([0.25, -0.1, -0.95])
    n = n / np.linalg.norm(n)
    n = -n if n[2] < 0 else n
    depth, z = plane_image(n, 2.0, noise=0.012)
    quad = np.array([[280.0, 200], [350, 205], [346, 270], [276, 264]])
    rng = np.random.default_rng(1)
    bad = rng.random(depth.shape) < 0.12  # background seen through holes, and dropouts
    depth[bad] += 600
    depth[rng.random(depth.shape) < 0.05] = 0
    fit = survey.marker_plane_depths(depth, quad, K)
    assert fit is not None and fit.n_inliers > 0.6 * fit.n_pixels > 500
    truth = np.array([z[int(round(y)), int(round(x))] for x, y in quad])
    assert np.abs(fit.depths - truth).max() < 0.006, (fit.depths, truth)
    assert 0.005 < fit.rms_m < 0.03
    assert abs(float(fit.normal @ n)) > 0.99


def test_plane_fit_skips_markers_without_depth():
    depth = np.zeros((480, 640), np.uint16)
    quad = np.array([[280.0, 200], [350, 205], [346, 270], [276, 264]])
    assert survey.marker_plane_depths(depth, quad, K) is None
    depth[220:230, 300:310] = 2000  # 100 pixels, but not enough of the interior to count
    assert survey.marker_plane_depths(depth, quad, K, min_pixels=300) is None
    far = np.array([[620.0, 10], [700, 10], [700, 80], [620, 80]])  # mostly off the image
    assert survey.marker_plane_depths(np.full((480, 640), 2000, np.uint16), far, K) is not None
    assert survey.marker_plane_depths(depth, far + 1000, K) is None


def test_frame_keeps_depth_info_fields():
    f = survey.Frame("a", {}, None)
    assert f.depth_info is None and f.image is None and f.depth_png is None
