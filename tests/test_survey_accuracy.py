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


# --- 2. depth bias and residual bins --------------------------------------------------------


def biased(frames, s, b):
    """Make the readings d' = (d - b) / s, so that the solver must find s * d' + b = d."""
    for f in frames:
        if f.depth:
            f.depth = {i: np.where(v > 0, (v - b) / s, 0.0) for i, v in f.depth.items()}
    return frames


def test_depth_bias_is_recovered_and_binned():
    spec = survey.load_survey(ts.EXAMPLE)
    frames = biased(ts.make_frames(11, per_cam=14, depth=True), 1.03, 0.02)
    res = survey.solve_survey(spec, ts.CAMS, frames, depth_bias=True)
    assert res.depth_scale_sigma is not None and 0 < res.depth_scale_sigma < 0.06
    assert abs(res.depth_scale - 1.03) < 4 * res.depth_scale_sigma, res.depth_scale
    assert abs(res.depth_offset_m - 0.02) < 4 * res.depth_offset_sigma, res.depth_offset_m
    plain = survey.solve_survey(spec, ts.CAMS, frames, depth_bias=False)
    assert plain.depth_scale == 1.0 and plain.depth_scale_sigma is None
    assert res.depth_rms_m < plain.depth_rms_m
    n_depth = sum(int((v > 0).sum()) for f in frames if f.depth for v in f.depth.values())
    assert sum(b.count for b in res.depth_bins) <= n_depth
    assert [b.lo_m for b in res.depth_bins] == [0.0, 1.5, 2.5, 3.5]
    mid = res.depth_bins[1]
    assert mid.count > 20 and 0.4 * mid.assumed_mm < mid.rms_mm < 1.6 * mid.assumed_mm
    a, b = res.depth_sigma_fit
    assert 0.5 * survey.depth_sigma(2.0) < a + b * 4.0 < 1.6 * survey.depth_sigma(2.0)
    text = "\n".join(survey.format_report(res))
    assert (
        "depth bias" in text
        and "depth residuals by distance" in text
        and "fitted depth sigma" in text
    )


def test_no_depth_means_no_bias_unknowns():
    spec = survey.load_survey(ts.EXAMPLE)
    res = survey.solve_survey(spec, ts.CAMS, ts.make_frames(2))
    assert res.depth_scale_sigma is None and res.depth_bins[0].count == 0
    assert res.depth_sigma_fit is None


# --- 3. held-out checks, ruler, cross-validation -------------------------------------------


def spec_with(tmp_path, extra="", check=False):
    text = ts.EXAMPLE.read_text()
    if check:
        text = text.replace("z = 2.02", 'z = 2.02\ncheck = ["z"]')
    path = tmp_path / "survey.toml"
    path.write_text(text + extra)
    return survey.load_survey(path)


def test_check_coordinate_is_left_free_and_reported(tmp_path):
    spec = spec_with(tmp_path, check=True)
    assert spec.markers[0].coords[2].check and spec.markers[0].coords[2].free
    res = survey.solve_survey(spec, ts.CAMS, ts.make_frames(1))
    (row,) = res.checks
    assert (row.marker, row.axis, row.given) == (0, "z", 2.02)
    assert res.markers[0].center[2] != 2.02  # solved, not fixed
    assert abs(row.diff) < 0.04 and 0 < row.sigma < 0.1
    assert "check id 0 z" in "\n".join(survey.format_report(res))
    with pytest.raises(ValueError):  # nothing to compare a free coordinate with
        bad = tmp_path / "bad.toml"
        bad.write_text('[[marker]]\nid = 1\nkind = "floor"\ncheck = ["z"]\n')
        survey.load_survey(bad)


def corner_pt(i, pt):
    c = camcal.marker_corners_world(ts.TRUTH[i], ts.SIZE)
    return np.array(ts.TRUTH[i].center) if pt == "c" else c[pt]


def test_ruler_predicts_a_measured_span(tmp_path):
    truth = float(np.linalg.norm(corner_pt(5, 1) - corner_pt(1, "c")))
    extra = (
        f'\n[[ruler]]\nname = "5 to 1"\na = 5\na_pt = 1\nb = 1\nb_pt = "c"\nlength_m = {truth}\n'
        f"[[ruler]]\na = 3\nlength_m = {ts.SIZE}\n"
    )
    spec = spec_with(tmp_path, extra)
    assert spec.rulers[1].a_pt == 0 and spec.rulers[1].b == 3 and spec.rulers[1].b_pt == 1
    res = survey.solve_survey(spec, ts.CAMS, ts.make_frames(1))
    span, side = res.rulers
    assert abs(span.diff) < 0.02 and 0 < span.sigma_m < 0.1, (span, truth)
    assert abs(span.sigmas) < 4
    assert side.predicted_m == pytest.approx(ts.SIZE) and "size_m" in side.note
    assert "ruler 5 to 1" in "\n".join(survey.format_report(res))


def test_cross_validation_predicts_held_out_frames():
    spec = survey.load_survey(ts.EXAMPLE)
    frames = ts.make_frames(3, per_cam=10, depth=True)
    cv = survey.cross_validate(spec, ts.CAMS, frames, 4, seed=1)
    assert cv.failed_folds == [] and cv.heldout_corners > 100
    assert cv.heldout_rms_px < 1.2, cv
    assert cv.heldout_depth_rms_m is not None and cv.heldout_depth_rms_m < 0.06
    assert cv.spread_m and max(cv.spread_m.values()) < 0.06
    assert all(cv.jackknife_m[i] >= cv.spread_m[i] for i in cv.spread_m)
    assert "cross-validation, 4 folds" in "\n".join(survey.format_cv(cv))
    with pytest.raises(ValueError):
        survey.cross_validate(spec, ts.CAMS, frames, 1)


# --- 4. archive and offline re-solve --------------------------------------------------------


def test_resolve_redetects_archived_images(tmp_path, monkeypatch):
    import test_camcal

    monkeypatch.setattr(test_camcal, "SIZE", ts.SIZE)
    kk = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    (tmp_path / "cameras").mkdir()
    camcal.save_intrinsics(
        tmp_path / "cameras" / "a.json", "a", camcal.Intrinsics(kk, np.zeros(5), 0.1, (640, 480))
    )
    (tmp_path / "survey_frames" / "a").mkdir(parents=True)
    rows = []
    views = [
        ((2.0, 1.2, 1.3), 90.0, 5.0),
        ((2.5, 2.0, 1.2), -90.0, 5.0),
        ((1.5, 1.8, 1.3), 180.0, 0.0),
        ((2.2, 1.2, 1.4), 40.0, -35.0),
    ]
    for n, (pos, yaw, pitch) in enumerate(views):
        img = test_camcal.render(list(ts.TRUTH.values()), pos, yaw, pitch)
        rel = f"survey_frames/a/{n:04d}.jpg"
        cv2.imwrite(str(tmp_path / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"camera": "a", "corners": {}, "depth": None, "image": rel, "depth_png": None})
    rows.append({"camera": "a", "corners": {"0": [[0, 0]] * 4, "5": [[9, 9]] * 4}, "depth": None})
    (tmp_path / "survey_frames.json").write_text(json.dumps(rows))
    lines, res = survey.resolve(tmp_path, survey_path=ts.EXAMPLE, cv_folds=2)
    text = "\n".join(lines)
    assert res is not None and "re-detected from images" in text and "cross-validation" in text
    assert res.rms_all_px < 2.5, text
    out = tmp_path / "report.txt"
    code = survey.main(
        ["resolve", "--config", str(tmp_path), "--survey", str(ts.EXAMPLE), "--out", str(out)]
    )
    assert code == 0 and "re-detected from images" in out.read_text()


# --- 6. repeatability -----------------------------------------------------------------------


def test_compare_markers_reports_differences():
    a = {
        1: camcal.Marker(1, (1.0, 1.0, 1.0), "wall", 90.0),
        2: camcal.Marker(2, (0, 0, 0), "wall", 0),
    }
    b = {
        1: camcal.Marker(1, (1.03, 1.0, 1.04), "wall", 90.0),
        3: camcal.Marker(3, (0, 0, 0), "wall", 0),
    }
    diffs, only_a, only_b = survey.compare_markers(a, b)
    assert only_a == [2] and only_b == [3]
    assert np.linalg.norm(diffs[1]) == pytest.approx(0.05)
    assert "rms 5.0 cm" in "\n".join(survey.format_comparison(diffs, only_a, only_b))


# --- 5. depth-noise and 6. survey-compare scripts -------------------------------------------


def test_depth_noise_recovers_sigma_and_plane_residual():
    dn = load_script("depth-noise")
    rng = np.random.default_rng(0)
    v, u = np.mgrid[0:480, 0:640]
    inv = 1.0 / 2000.0 + 2e-8 * (u - 320) + 1e-8 * (v - 240)  # a tilted plane, 1/z linear
    clean = 1.0 / inv
    stack = (clean + rng.normal(0, 6.0, (40, 480, 640))).round().astype(np.uint16)
    res = dn.analyse(stack)
    assert res["distance_m"] == pytest.approx(2.0, abs=0.02)
    assert res["temporal_sigma_mm"] == pytest.approx(6.0, abs=0.5)
    assert res["spatial_rms_mm"] < 2.0  # mean of 40 frames about the true plane: 6/sqrt(40)


def test_depth_noise_registration_offset_and_flat_scene_warning():
    dn = load_script("depth-noise")
    depth = np.full((120, 160), 3000.0)
    depth[40:80, 50:110] = 1500.0  # a box in front of a wall
    shifted = np.roll(depth, (2, 3), axis=(0, 1))  # depth lands 3 px right, 2 px down
    gray = np.full((120, 160), 90.0)
    gray[40:80, 50:110] = 200.0
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5)
    dx, dy, peak = dn.registration_offset(gray, shifted)
    assert (dx, dy) == pytest.approx((3.0, 2.0), abs=0.4) and peak > dn.MIN_PEAK
    _, _, flat_peak = dn.registration_offset(
        np.random.default_rng(1).normal(100, 5, (120, 160)), np.full((120, 160), 2000.0)
    )
    assert flat_peak < dn.MIN_PEAK


def test_depth_noise_csv_rows_append(tmp_path):
    dn = load_script("depth-noise")
    row = dict.fromkeys(dn.COLUMNS, 1)
    dn.append_csv(tmp_path / "n.csv", row)
    dn.append_csv(tmp_path / "n.csv", row)
    assert len((tmp_path / "n.csv").read_text().splitlines()) == 3  # header + 2 rows


def test_survey_compare_script(tmp_path, capsys):
    sc = load_script("survey-compare")
    spec = survey.load_survey(ts.EXAMPLE)
    res = survey.solve_survey(spec, ts.CAMS, ts.make_frames(1))
    a, b = tmp_path / "a.toml", tmp_path / "b.toml"
    a.write_text(survey.markers_toml(res, spec.size_m))
    shifted = {i: m for i, m in res.markers.items()}
    shifted[0] = camcal.Marker(
        0, tuple(np.array(res.markers[0].center) + [0.03, 0, 0]), res.markers[0].kind,
        res.markers[0].yaw_deg, res.markers[0].roll_deg,
    )  # fmt: skip
    res.markers = shifted
    b.write_text(survey.markers_toml(res, spec.size_m))
    assert sc.main([str(a), str(b)]) == 0
    assert "max 3.0 cm" in capsys.readouterr().out


# --- 7. track error bars --------------------------------------------------------------------


def _pose_scene():
    from ledroom import trackerr

    markers = {i: m for i, m in ts.TRUTH.items() if i in (0, 1, 2, 3, 4, 5)}
    kk = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    pose0 = camcal.Pose((2.0, 1.2, 1.3), 90.0, 5.0, 0.0, tuple(markers))
    R = camcal.camera_rotation(90.0, 5.0)
    t = -R @ np.array(pose0.position)
    rvec = cv2.Rodrigues(R)[0]
    clean = {}
    for i, m in markers.items():
        w = camcal.marker_corners_world(m, ts.SIZE)
        clean[i] = cv2.projectPoints(w, rvec, t, kk, np.zeros(5))[0].reshape(-1, 2)
    return trackerr, markers, kk, pose0, clean


def test_camera_sigma_matches_monte_carlo():
    trackerr, markers, kk, pose0, clean = _pose_scene()
    cov = trackerr.camera_covariance(pose0, markers, ts.SIZE, kk, np.zeros(5), 0.5)
    sig = trackerr.camera_sigmas(pose0, cov)
    rng = np.random.default_rng(0)
    pos = []
    for _ in range(150):
        det = {i: c + rng.normal(0, 0.5, c.shape) for i, c in clean.items()}
        try:
            p = camcal.solve_pose(det, markers, ts.SIZE, kk, np.zeros(5))
        except ValueError:
            continue
        pos.append(p.position)
    if len(pos) < 100:
        pytest.skip("synthetic markers not all in view")
    mc = np.std(np.array(pos), axis=0)
    assert np.allclose([sig["x"], sig["y"], sig["z"]], mc, rtol=0.5), (sig, mc)


def test_tag_sigma_grows_with_range_and_has_camera_part():
    trackerr, markers, kk, pose0, _ = _pose_scene()
    cov = trackerr.camera_covariance(pose0, markers, ts.SIZE, kk, np.zeros(5), 0.5)
    near = trackerr.tag_sigma(pose0, cov, np.array([0.0, 0.0, 1.0]), 600.0, 0.1, 0.5)
    far = trackerr.tag_sigma(pose0, cov, np.array([0.0, 0.0, 3.0]), 600.0, 0.1, 0.5)
    assert np.linalg.norm(far) > 2 * np.linalg.norm(near)
    assert np.all(near > 0)
    assert trackerr.camera_covariance(pose0, {}, ts.SIZE, kk, np.zeros(5)) is None


def test_static_noise_window_slides():
    from ledroom import trackerr

    sn = trackerr.StaticNoise(window_s=5.0)
    assert sn.add(1, 0.0, [0, 0, 0]) is None and sn.add(1, 1.0, [0.01, 0, 0]) is None
    s = sn.add(1, 2.0, [0.02, 0, 0])
    assert s[0] == pytest.approx(0.01) and s[1] == 0
    for k in range(3, 20):  # old samples leave: a constant position has zero spread
        s = sn.add(1, float(k) + 10, [1.0, 1.0, 1.0])
    assert np.allclose(s, 0)


def test_track_log_header_and_old_log_refused(tmp_path):
    from types import SimpleNamespace

    cl = load_script("camera-live")
    mode = cl.TrackMode.__new__(cl.TrackMode)
    mode.args = SimpleNamespace(log=str(tmp_path / "t.csv"))
    mode.cols, mode.writer, mode.fh, mode.temp_c, mode.status_t = [], None, None, 21.5, 5.0
    found = {7: (np.array([1.0, 2.0, 0.5]), np.array([0.01, 0.01, 0.03]), None)}
    cam = {"x": 0.01, "y": 0.01, "z": 0.01, "yaw_deg": 0.2, "pitch_deg": 0.2}
    mode._log(found, {"position": [1, 2], "sharpness": 0.5}, 4.9, "markers", cam)
    mode.fh.close()
    rows = (tmp_path / "t.csv").read_text().splitlines()
    head, row = rows[0].split(","), rows[1].split(",")
    assert len(head) == len(row) and row[head.index("temp_c")] == "21.5"
    assert row[head.index("pose_src")] == "markers" and row[head.index("sz")] == "0.0300"
    assert row[head.index("static_sx")] == ""  # fewer than 3 samples: blank, not zero
    old = tmp_path / "old.csv"
    old.write_text("t,tag,x,y,z\n")
    mode.args = SimpleNamespace(log=str(old))
    mode.writer = None
    with pytest.raises(SystemExit):
        mode._log(found, None, 4.9, "saved", None)


# --- size_m per marker ----------------------------------------------------------------------


def test_per_marker_size_scales_corners_survey_and_roundtrips(tmp_path):
    m = camcal.Marker(1, (0.0, 0.0, 1.0), "wall", 90.0, 0.0, 0.18)
    assert np.ptp(camcal.marker_corners_world(m, 0.15)[:, 0]) + np.ptp(
        camcal.marker_corners_world(m, 0.15)[:, 1]
    ) == pytest.approx(0.18)
    assert camcal.marker_corners_world(camcal.Marker(1, (0, 0, 1), "wall", 90.0), 0.15).shape == (
        4,
        3,
    )
    # survey: marker 3 is really 16 cm; frames are rendered from the true geometry
    text = ts.EXAMPLE.read_text().replace("id = 3\n", "id = 3\nsize_m = 0.16\n", 1)
    path = tmp_path / "s.toml"
    path.write_text(text)
    spec = survey.load_survey(path)
    assert spec.side(3) == 0.16 and spec.side(0) == spec.size_m
    res = survey.solve_survey(spec, ts.CAMS, ts.make_frames(1))
    assert res.markers[3].size_m == 0.16 and res.markers[0].size_m is None
    out = tmp_path / "m.toml"
    out.write_text(survey.markers_toml(res, spec.size_m))
    _, loaded = camcal.load_markers(out)
    assert loaded[3].size_m == 0.16 and loaded[0].size_m is None


# --- A. detection screening -----------------------------------------------------------------


def test_screen_detections_rejects_bowtie_tiny_and_edge_on():
    kk = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    d0 = np.zeros(5)

    def quad(width, skew=0.0):  # a square seen from the front, optionally foreshortened
        return np.array(
            [
                [300, 200 + skew],
                [300 + width, 200],
                [300 + width, 200 + width],
                [300, 200 + width - skew],
            ],
            float,
        )

    good = quad(100)
    bow = good[[0, 2, 1, 3]]
    tiny = quad(12)
    edge_on = np.array([[300, 200], [326, 190], [326, 290], [300, 300]], float)  # steep
    kept, why = camcal.screen_detections({1: good, 2: bow, 3: tiny, 4: edge_on}, kk, d0)
    assert sorted(kept) == [1]
    assert "convex" in why[2] and "px" in why[3] and "off face-on" in why[4]
    assert camcal.view_angle_deg(good, kk, d0) < 15


# --- B. stationary keyframes ----------------------------------------------------------------


def test_corner_sigma_averages_floors_and_widens_with_angle():
    rng = np.random.default_rng(0)
    base = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    obs = [base + rng.normal(0, 0.4, base.shape) for _ in range(16)]
    mean, sig = survey.corner_sigma(obs)
    assert np.abs(mean - base).max() < 0.4 and np.all(sig > 0.05) and np.all(sig < 0.2)
    _, floored = survey.corner_sigma([base] * 8)
    assert np.allclose(floored, survey.SIGMA_FLOOR_PX)
    _, oblique = survey.corner_sigma([base] * 8, 60.0)
    assert np.allclose(oblique, survey.SIGMA_FLOOR_PX / np.cos(np.radians(60.0)))


def test_still_gate_waits_for_stillness_and_restarts_on_motion():
    gate = survey.StillGate(0.5, 0.5)
    base = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    out = None
    for k in range(10):  # moving 5 px per frame: never still
        assert gate.add(k * 0.1, {1: base + 5 * k}) is None
    for k in range(10, 20):  # then still
        out = gate.add(k * 0.1, {1: base + 50}) or out
    assert out is not None and len(out[0]) >= 3
    assert all(np.allclose(r[1], base + 50) for r in out[0])


def test_per_observation_sigma_changes_the_weighting():
    noisy = ts.make_frames(2, noise=0.5)
    spec = survey.load_survey(ts.EXAMPLE)
    # frames carrying a tiny sigma are trusted more: same data, different weights
    tight = [
        survey.Frame(f.camera, f.corners, f.depth, sigma_px={i: np.full(4, 0.1) for i in f.corners})
        for f in noisy
    ]
    a = survey.solve_survey(spec, ts.CAMS, noisy)
    b = survey.solve_survey(spec, ts.CAMS, tight)
    assert a.rms_px != b.rms_px
    assert max(max(s) for s in b.sigma_m.values()) < max(max(s) for s in a.sigma_m.values())


# --- C. outliers ----------------------------------------------------------------------------


def test_outlier_observation_is_dropped_and_improves_the_fit():
    spec = survey.load_survey(ts.EXAMPLE)
    frames = ts.make_frames(3, per_cam=12)
    f0 = frames[0]
    i0 = sorted(f0.corners)[0]
    bad = [
        survey.replace(f0, corners={**f0.corners, i0: f0.corners[i0] + np.array([25.0, -18.0])})
    ] + frames[1:]
    plain = survey.solve_survey(spec, ts.CAMS, bad)
    gated = survey.solve_survey(spec, ts.CAMS, bad, outlier_rounds=3)
    assert gated.dropped_obs.get(i0, 0) >= 1
    assert gated.rms_all_px < plain.rms_all_px
    assert "outliers dropped" in "\n".join(survey.format_report(gated))


def test_weak_marker_seen_once_is_flagged():
    spec = survey.load_survey(ts.EXAMPLE)
    res = survey.solve_survey(spec, ts.CAMS, ts.make_frames(1, single_17=True), outlier_rounds=1)
    assert res.weak == [17] and "WEAK" in "\n".join(survey.format_report(res))
    assert res.variance_factor >= 1.0


# --- F. honest uncertainty ------------------------------------------------------------------


def test_cluster_bootstrap_resamples_positions_and_gives_intervals():
    spec = survey.load_survey(ts.EXAMPLE)
    frames = ts.make_frames(4, per_cam=12)
    base = survey.solve_survey(spec, ts.CAMS, frames)
    groups = survey.camera_clusters(frames, base.frame_poses)
    assert sorted(k for g in groups for k in g) == list(range(len(frames)))
    # the same spot filmed twice is one cluster
    twice = frames + [frames[0]]
    p2 = base.frame_poses + [base.frame_poses[0]]
    assert any(len(g) >= 2 for g in survey.camera_clusters(twice, p2))
    b = survey.bootstrap_survey(spec, ts.CAMS, frames, 6, base=base)
    assert b is not None and b.n_ok >= 4 and b.half_m
    assert all(0 < max(h) < 0.5 for h in b.half_m.values())
    assert any("95%" in line for line in survey.format_bootstrap(b))
    one = survey.bootstrap_survey(spec, ts.CAMS, frames[:1], 3)
    assert one is None


# --- G. coverage ----------------------------------------------------------------------------


def test_coverage_counts_views_spread_and_flags_weak_markers():
    spec = survey.load_survey(ts.EXAMPLE)
    res = survey.solve_survey(spec, ts.CAMS, ts.make_frames(1, single_17=True))
    rows = {r.marker: r for r in survey.coverage(res)}
    assert rows[17].keyframes == 1 and rows[17].spread_deg == 0.0 and rows[17].needs_more
    assert rows[0].keyframes == res.n_keyframes[0] and rows[0].spread_deg > 0
    text = "\n".join(survey.format_report(res))
    assert "need more views" in text and "17" in text.split("need more views")[1]


# --- D. soft constraints --------------------------------------------------------------------


def test_soft_constraints_absorb_a_wrong_given_value_and_report_it():
    spec = survey.load_survey(ts.EXAMPLE)
    frames = ts.make_frames(5, per_cam=12)
    # find a marker with a given (fixed) coordinate and make the given value 2 cm wrong
    i, a = next(
        (i, a)
        for i, ms in spec.markers.items()
        for a, c in enumerate(ms.coords)
        if not c.free and c.shared is None
    )
    ms = spec.markers[i]
    wrong = [*ms.coords]
    wrong[a] = survey.Coord(value=ms.coords[a].value + 0.02)
    spec.markers[i] = survey.replace(ms, coords=tuple(wrong))
    hard = survey.solve_survey(spec, ts.CAMS, frames)
    soft = survey.solve_survey(spec, ts.CAMS, frames, soft=True)
    assert soft.rms_all_px < hard.rms_all_px
    row = next(c for c in soft.constraints if c.marker == i and c.axis == "xyz"[a])
    assert row.kind == "fixed" and row.residual_m < -0.003  # moved toward the truth
    assert not hard.constraints
    assert "soft constraints" in "\n".join(survey.format_report(soft))


def test_soft_sigma_overrides_parse(tmp_path):
    text = ts.EXAMPLE.read_text().replace("id = 3\n", "id = 3\nsigma_m = 0.002\n", 1)
    path = tmp_path / "s.toml"
    path.write_text("soft_sigma_m = 0.01\n" + text)
    spec = survey.load_survey(path)
    assert spec.soft_sigma_m == 0.01 and spec.markers[3].sigma_m == 0.002


# --- H. camera to array offset --------------------------------------------------------------


def test_array_offset_rotates_into_the_room_and_loads_from_file(tmp_path):
    pose = camcal.Pose((1.0, 2.0, 1.5), 90.0, 0.0, 0.1, (1,))
    assert pose.mic_array() == ((1.0, 2.0), 90.0)  # unchanged without an offset
    # camera looks along +y; its right is +x, so 0.1 m right moves the array to x 1.1
    pos, facing = pose.mic_array(camcal.ArrayOffset(x=0.1, z=0.2, yaw_deg=5.0))
    assert pos == pytest.approx((1.1, 2.2)) and facing == 95.0
    # 3 cm down in a level camera changes z only, not the floor-plane position
    assert pose.mic_array(camcal.ArrayOffset(y=0.03))[0] == (1.0, 2.0)
    assert not camcal.load_array_offset(tmp_path, "kinect").verified
    assert camcal.load_array_offset(tmp_path, "kinect").y == 0.03
    assert camcal.load_array_offset(tmp_path, "eye") == camcal.DEFAULT_ARRAY_OFFSETS["eye"]
    (tmp_path / "cameras").mkdir()
    (tmp_path / "cameras" / "eye_array_offset.toml").write_text("x = 0.05\nyaw_deg = -2.0\n")
    got = camcal.load_array_offset(tmp_path, "eye")
    assert got.x == 0.05 and got.yaw_deg == -2.0 and got.verified


# --- E. second-order unknowns ---------------------------------------------------------------


def test_refine_intrinsics_and_registration_run_and_stay_near_truth():
    spec = survey.load_survey(ts.EXAMPLE)
    frames = ts.make_frames(6, per_cam=10, depth=True)
    base = survey.solve_survey(spec, ts.CAMS, frames, depth_bias=True)
    res = survey.solve_survey(
        spec, ts.CAMS, frames, depth_bias=True, register=True, refine_intrinsics=True
    )
    assert res.registration_px is not None and max(map(abs, res.registration_px)) < 3.0
    assert set(res.intrinsics) == set(ts.CAMS)
    for name, vals in res.intrinsics.items():
        K = ts.CAMS[name].K
        assert vals["fx"][0] == pytest.approx(K[0, 0], rel=0.02) and vals["fx"][1] > 0
    assert res.rms_all_px <= base.rms_all_px * 1.2
    text = "\n".join(survey.format_report(res))
    assert "refined intrinsics" in text and "registration shift" in text
    assert not base.intrinsics and base.registration_px is None
