"""survey.check_spec: the owner's given values against what the data say (synthetic room)."""

from dataclasses import replace

import pytest

pytest.importorskip("cv2")

from test_survey import CAMS, EXAMPLE, make_frames  # noqa: E402  (the synthetic room generator)

from ledroom import survey  # noqa: E402

KW = dict(soft=True)


def _wrong(spec, i, **changes):
    return replace(spec, markers={**spec.markers, i: replace(spec.markers[i], **changes)})


def _solve(spec, frames):
    res = survey.solve_survey(spec, CAMS, frames, **KW)
    return res, survey.check_spec(spec, CAMS, frames, res, refits=6, **KW)


def test_correct_spec_has_no_conflicts():
    spec = survey.load_survey(EXAMPLE)
    _, conflicts = _solve(spec, make_frames(1))
    assert conflicts == [], survey.format_spec_check(conflicts)
    assert survey.format_spec_check(conflicts) == ["spec check: no conflicts"]


def test_wrong_z_and_wrong_wall_yaw_are_flagged():
    spec = survey.load_survey(EXAMPLE)
    bad_z = spec.markers[3].coords  # floor marker 3: z = 0 in the file, truth 0
    spec = _wrong(spec, 3, coords=(bad_z[0], bad_z[1], survey.Coord(0.3)))  # given 0.3 m up
    spec = _wrong(spec, 4, yaw_deg=90.0)  # wall at y = MAX_Y faces 270, not 90
    _, conflicts = _solve(spec, make_frames(1))
    lines = survey.format_spec_check(conflicts)
    assert lines[0].startswith("SPEC CONFLICTS") and "config/survey.toml" in lines[-1], lines
    z = [c for c in conflicts if c.marker == 3 and c.topic == "coordinate"]
    assert z and abs(abs(z[0].diff_m) - 0.3) < 0.1 and z[0].sigmas > 3, lines
    yaw = [c for c in conflicts if c.marker == 4 and c.topic == "yaw"]
    assert yaw and yaw[0].diff_deg > 150 and "270" in yaw[0].data, lines


def test_geometry_unseen_and_outlier_conflicts():
    spec = survey.load_survey(EXAMPLE)
    frames = make_frames(8)
    for f in frames:
        f.corners.pop(18, None)
    res = survey.solve_survey(spec, CAMS, frames, **KW)
    res = replace(
        res,
        shared={**res.shared, "H": -2.0},
        dropped_obs={5: 100},
        markers={**res.markers, 7: replace(res.markers[7], center=res.markers[3].center)},
    )
    topics = {(c.marker, c.topic) for c in survey.check_spec(spec, CAMS, frames, res, refits=0)}
    assert (None, "geometry") in topics  # H negative
    assert (3, "geometry") in topics  # markers 3 and 7 on the same spot
    assert (18, "unseen") in topics and (5, "outliers") in topics
    quiet = survey.check_spec(spec, CAMS, frames, res, refits=0, include_unseen=False)
    assert (18, "unseen") not in {(c.marker, c.topic) for c in quiet}
