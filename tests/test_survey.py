"""ledroom.survey on a synthetic room with the owner's constraint layout (cv2 for the start)."""

from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from ledroom import camcal, survey  # noqa: E402
from ledroom.camcal import Marker  # noqa: E402

EXAMPLE = Path(__file__).resolve().parent.parent / "config" / "survey.example.toml"
SIZE = 0.15
TRUTH_SHARED = {"MAX_X": 4.2, "MAX_Y": 3.6, "H": 2.5, "X0": 0.03}
TRUTH = {
    0: Marker(0, (4.09, 0.0, 2.02), "wall", 90.0, 0.4),
    5: Marker(5, (2.0, 0.0, 1.4), "wall", 90.0, -0.6),
    1: Marker(1, (0.11, 0.0, 1.1), "wall", 90.0, 0.2),
    2: Marker(2, (4.09, 3.6, 1.3), "wall", 270.0, 0.5),
    4: Marker(4, (1.8, 3.6, 1.7), "wall", 270.0, -0.3),
    18: Marker(18, (0.03, 1.8, 1.2), "wall", 0.0, 0.0),
    3: Marker(3, (2.0, 1.5, 0.0), "floor", 30.0),
    7: Marker(7, (3.0, 2.5, 0.0), "floor", 200.0),
    19: Marker(19, (1.5, 1.2, 2.5), "ceiling", 75.0),
    17: Marker(17, (3.0, 2.0, 2.5), "ceiling", 10.0),
}
CAMS = {
    "a": survey.Camera("a", np.array([[450.0, 0, 320], [0, 450, 240], [0, 0, 1]]), np.zeros(5)),
    "b": survey.Camera("b", np.array([[420.0, 0, 318], [0, 422, 243], [0, 0, 1]]), np.zeros(5)),
}


CORNERS = {i: camcal.marker_corners_world(m, SIZE) for i, m in TRUTH.items()}
NORMAL = {i: camcal.marker_axes(m)[2] for i, m in TRUTH.items()}


def _project(i, R, t, K):
    X = CORNERS[i] @ R.T + t
    uv = X @ K.T
    return uv[:, :2] / uv[:, 2:3], X[:, 2]


def make_frames(seed, per_cam=10, noise=0.3, depth=False, single_17=False):
    rng = np.random.default_rng(seed)
    frames = []
    centres = {i: np.array(m.center) for i, m in TRUTH.items()}
    for name, cam in CAMS.items():
        n, tries = 0, 0
        while n < per_cam:
            tries += 1
            pos = rng.uniform([0.6, 0.6, 0.8], [3.8, 3.0, 1.8])
            ids = list(TRUTH)
            aim = ids[n % len(ids)]  # every marker is aimed at in turn, with a partner nearby
            tgt = (centres[aim] + centres[ids[(n + 3) % len(ids)]]) / 2 + rng.normal(0, 0.1, 3)
            d = tgt - pos
            if not 1.0 < np.linalg.norm(d) < 3.2:
                continue
            yaw = np.degrees(np.arctan2(d[1], d[0]))
            pitch = np.degrees(np.arctan2(d[2], np.hypot(d[0], d[1])))
            R = camcal.camera_rotation(yaw, pitch)
            t = -R @ pos
            corners, dep = {}, {}
            for i in TRUTH:
                uv, z = _project(i, R, t, cam.K)
                facing = NORMAL[i] @ (pos - centres[i]) / np.linalg.norm(pos - centres[i])
                inside = (uv > 6).all() and (uv[:, 0] < 634).all() and (uv[:, 1] < 474).all()
                if (z > 0.3).all() and inside and facing > 0.3:
                    corners[i] = uv + rng.normal(0, noise, uv.shape)
                    dep[i] = z + rng.normal(0, 1, 4) * survey.depth_sigma(z)
            wall = any(TRUTH[i].kind == "wall" for i in corners)
            if aim not in corners or (tries < 600 and (len(corners) < 3 or not wall)):
                continue  # the aimed marker is seen, with neighbours to tie it to the rest
            frames.append(survey.Frame(name, corners, dep if depth else None))
            n, tries = n + 1, 0
    if single_17:
        seen = False
        for f in frames:
            if 17 in f.corners:
                if seen:
                    del f.corners[17]
                    if f.depth:
                        del f.depth[17]
                seen = True
        assert seen
    return frames


def errors(res):
    pos = max(
        np.linalg.norm(np.array(res.markers[i].center) - TRUTH[i].center) for i in res.markers
    )
    sh = max(abs(res.shared[k] - v) for k, v in TRUTH_SHARED.items() if k in res.shared)
    return pos, sh


def test_example_config_is_the_owners_layout():
    spec = survey.load_survey(EXAMPLE)
    assert sorted(spec.markers) == [0, 1, 2, 3, 4, 5, 7, 17, 18, 19]
    assert spec.size_m == 0.15 and spec.source_size_m == 0.10
    c = spec.markers[0].coords
    assert (c[0].shared, round(c[0].value, 2), c[1].value, c[2].value) == (
        "MAX_X",
        -0.11,
        0.0,
        2.02,
    )
    assert spec.markers[1].coords[0].value == 0.11 and spec.markers[1].coords[2].free
    assert spec.markers[19].coords[2].shared == "H" and spec.markers[19].kind == "ceiling"
    assert spec.markers[18].coords[0].shared == "X0"


def test_ceiling_and_roll_axes():
    c = camcal.marker_corners_world(Marker(19, (1.0, 1.0, 2.5), "ceiling", 0.0), 0.2)
    assert np.allclose(c[:, 2], 2.5)
    right, up, normal = camcal.marker_axes(Marker(19, (0, 0, 0), "ceiling", 0.0))
    assert np.allclose(normal, [0, 0, -1]) and np.allclose(up, [1, 0, 0])
    assert np.allclose(np.cross(right, up), normal)
    r2, u2, n2 = camcal.marker_axes(Marker(0, (0, 0, 0), "wall", 90.0, 10.0))
    assert np.allclose(np.cross(r2, u2), n2) and np.isclose(u2[2], np.cos(np.radians(10)))


def test_survey_recovers_room_from_two_cameras():
    spec = survey.load_survey(EXAMPLE)
    res = survey.solve_survey(spec, CAMS, make_frames(1))
    pos, sh = errors(res)
    assert pos < 0.02, survey.format_report(res)
    assert sh < 0.02, res.shared
    assert res.unseen == [] and res.rms_all_px < 0.6
    assert all(s < 0.05 for ss in res.sigma_m.values() for s in ss)
    for i, m in res.markers.items():  # in-plane angles too
        if m.kind != "wall":
            d = (m.yaw_deg - TRUTH[i].yaw_deg + 180) % 360 - 180
            assert abs(d) < 2.0
        else:
            assert abs(m.roll_deg - TRUTH[i].roll_deg) < 2.5


def test_fixed_coordinates_stay_fixed():
    spec = survey.load_survey(EXAMPLE)
    res = survey.solve_survey(spec, CAMS, make_frames(2))
    m, s = res.markers, res.shared
    assert m[1].center[0] == 0.11 and m[1].center[1] == 0.0
    assert m[0].center[1] == 0.0 and m[0].center[2] == 2.02
    assert np.isclose(m[0].center[0], s["MAX_X"] - 0.11) and np.isclose(
        m[2].center[0], s["MAX_X"] - 0.11
    )
    assert m[2].center[1] == s["MAX_Y"] and m[4].center[1] == s["MAX_Y"]
    assert m[3].center[2] == 0.0 and m[7].center[2] == 0.0
    assert m[19].center[2] == s["H"] == m[17].center[2]
    assert m[18].center[0] == s["X0"]


def test_depth_helps():
    spec = survey.load_survey(EXAMPLE)
    plain, with_depth = [], []
    for seed in (5, 6, 7):
        fr = make_frames(seed, depth=True)
        plain.append(errors(survey.solve_survey(spec, CAMS, fr, use_depth=False)))
        with_depth.append(errors(survey.solve_survey(spec, CAMS, fr)))
    assert np.mean(with_depth) < np.mean(plain), (plain, with_depth)
    assert max(e[0] for e in with_depth) < 0.02, with_depth  # 2 cm with depth on these seeds


def test_marker_seen_once_is_solved():
    spec = survey.load_survey(EXAMPLE)
    res = survey.solve_survey(spec, CAMS, make_frames(7, single_17=True))
    assert 17 in res.markers
    err = np.linalg.norm(np.array(res.markers[17].center) - TRUTH[17].center)
    assert err < 0.05  # one frame only: looser than the rest, and its sigma says so
    assert err < 4 * np.linalg.norm(res.sigma_m[17]) and max(res.sigma_m[17]) > 0.01


def test_unseen_marker_is_reported_and_toml_loads(tmp_path):
    spec = survey.load_survey(EXAMPLE)
    frames = make_frames(8)
    for f in frames:
        f.corners.pop(18, None)
    res = survey.solve_survey(spec, CAMS, frames)
    assert res.unseen == [18]
    out = tmp_path / "markers.toml"
    out.write_text(survey.markers_toml(res, spec.size_m))
    size, loaded = camcal.load_markers(out)
    assert size == 0.15 and sorted(loaded) == [0, 1, 2, 3, 4, 5, 7, 17, 19]
    assert loaded[17].kind == "ceiling"
    assert np.allclose(loaded[3].center, res.markers[3].center, atol=1e-4)


def test_rendered_images_end_to_end(monkeypatch):
    import test_camcal  # its render() helper draws synthetic marker images

    monkeypatch.setattr(test_camcal, "SIZE", SIZE)
    render = test_camcal.render
    spec = survey.load_survey(EXAMPLE)
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    cams = {"a": survey.Camera("a", K, np.zeros(5))}
    frames = []
    for pos, yaw, pitch in [
        ((2.0, 1.2, 1.3), 90.0, 5.0),
        ((2.5, 2.0, 1.2), -90.0, 5.0),
        ((1.5, 1.8, 1.3), 180.0, 0.0),
        ((2.2, 1.2, 1.4), 40.0, -35.0),
    ]:
        img = render(list(TRUTH.values()), pos, yaw, pitch)
        det = camcal.detect_room_markers(img)
        if det:
            frames.append(survey.Frame("a", det))
    assert len(frames) >= 3
    res = survey.solve_survey(spec, cams, frames)
    assert res.rms_all_px < 1.5, survey.format_report(res)
