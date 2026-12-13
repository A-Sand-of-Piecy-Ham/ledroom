"""WallFrame: tape distances placed on the survey's fitted wall lines (survey.py, config.py)."""

import math
from types import SimpleNamespace

import pytest

from ledroom import camcal
from ledroom.config import load_config
from ledroom.survey import WallFrame, load_walls, markers_toml

K2 = math.tan(math.radians(2.0))


def _result(walls, shared=None):
    shared = shared or {"MAX_X": 5.0, "MAX_Y": 4.0, "H": 2.5}
    return SimpleNamespace(
        shared=shared,
        shared_sigma={n: 0.01 for n in shared},
        markers={},
        sigma_m={},
        rms_px={},
        unseen=[],
        walls=walls,
    )


def test_square_frame_is_identity():
    wf = WallFrame({"MAX_X": 5.0, "MAX_Y": 4.0})
    assert wf.point(3.8, 0.1) == pytest.approx((3.8, 0.1))
    assert wf.point("MAX_X - 0.1", "MAX_Y") == pytest.approx((4.9, 4.0))
    assert wf.turn_deg("y=0") == 0.0


def test_y0_wall_turned_moves_y_by_slope_times_x():
    wf = WallFrame({"MAX_X": 5.0, "MAX_Y": 4.0}, {"y=0": K2})
    x, y = wf.point(3.8, 0.1)
    assert (x, y) == pytest.approx((3.8, 0.1 + 3.8 * K2))
    assert wf.turn_deg("y=0") == pytest.approx(2.0)


def test_max_x_minus_offset_lands_on_the_max_x_line():
    k = math.tan(math.radians(-1.5))
    wf = WallFrame({"MAX_X": 5.0, "MAX_Y": 4.0}, {"x=MAX_X": k})
    x, y = wf.point("MAX_X - 0.1", 2.0)
    assert x == pytest.approx(4.9 + k * 2.0)
    assert wf.turn_deg("x=MAX_X") == pytest.approx(1.5)  # an x line turns the other way


def test_both_lines_solved_jointly():
    kx, ky = 0.03, 0.02
    wf = WallFrame({"MAX_X": 5.0, "MAX_Y": 4.0}, {"x=MAX_X": kx, "y=MAX_Y": ky})
    x, y = wf.point("MAX_X - 0.1", "MAX_Y - 0.3")
    assert x == pytest.approx(4.9 + kx * y)
    assert y == pytest.approx(3.7 + ky * x)


def test_bad_coordinates_raise():
    wf = WallFrame({"MAX_X": 5.0})
    with pytest.raises(ValueError):
        wf.point("MAX_Z", 0.0)
    with pytest.raises(ValueError):
        wf.point("not a coordinate!", 0.0)


def test_markers_toml_round_trips_through_load_walls(tmp_path):
    res = _result({"y=0": (1.3, 0.1), "x=MAX_X": (-0.6, 0.1), "y=MAX_Y": (0.4, 0.1)})
    p = tmp_path / "markers.toml"
    p.write_text(markers_toml(res, 0.16))
    wf = load_walls(p)
    assert wf.shared == pytest.approx({"MAX_X": 5.0, "MAX_Y": 4.0})
    assert wf.slopes["y=0"] == pytest.approx(math.tan(math.radians(1.3)), abs=1e-6)
    assert wf.slopes["x=MAX_X"] == pytest.approx(math.tan(math.radians(-0.6)), abs=1e-6)
    assert wf.turn_deg("x=MAX_X") == pytest.approx(0.6, abs=1e-4)
    size, markers = camcal.load_markers(p)  # the extra table must not break the reader
    assert size == pytest.approx(0.16) and markers == {}


def test_load_walls_none_without_table(tmp_path):
    p = tmp_path / "markers.toml"
    p.write_text("size_m = 0.16\n")
    assert load_walls(p) is None


ROOM = """
{top}
[leds]
host = "wled.local"
path = {path}

[[array]]
name = "eye"
device = "Eye"
dtype = "int16"
mic_x = [-0.03, 0.03]
position = {pos}
facing_deg = 90.0
{extra}
"""


def _room(tmp_path, top="", path="[[0.0, 0.0], [5.0, 0.0]]", pos="[2.5, 0.0]", extra=""):
    p = tmp_path / "room.toml"
    p.write_text(ROOM.format(top=top, path=path, pos=pos, extra=extra))
    return p


def _markers(tmp_path):
    res = _result({"y=0": (2.0, 0.1)})
    (tmp_path / "markers.toml").write_text(markers_toml(res, 0.16))


def test_load_config_without_wall_frame_is_unchanged(tmp_path):
    c = load_config(_room(tmp_path))
    assert c.leds.path == ((0.0, 0.0), (5.0, 0.0))
    assert c.arrays[0].position == (2.5, 0.0) and c.arrays[0].facing_deg == 90.0


def test_strings_without_wall_frame_are_an_error(tmp_path):
    with pytest.raises(ValueError, match="wall_frame"):
        load_config(_room(tmp_path, pos='[2.5, "MAX_Y - 0.1"]'))
    with pytest.raises(ValueError, match="wall_frame"):
        load_config(_room(tmp_path, extra='wall = "y=0"'))


def test_load_config_with_wall_frame_places_points_on_fitted_walls(tmp_path):
    _markers(tmp_path)
    room = _room(
        tmp_path,
        top="wall_frame = true",
        path='[[0.0, 0.0], ["MAX_X - 0.1", 0.0]]',
        pos="[3.8, 0.1]",
        extra='wall = "y=0"',
    )
    c = load_config(room)
    assert c.leds.path[1] == pytest.approx((4.9, 4.9 * K2), abs=1e-5)
    assert c.arrays[0].position == pytest.approx((3.8, 0.1 + 3.8 * K2), abs=1e-5)
    assert c.arrays[0].facing_deg == pytest.approx(92.0, abs=1e-4)
    assert all(isinstance(v, float) for v in c.arrays[0].position)


def test_wall_frame_errors_name_the_file(tmp_path):
    room = _room(tmp_path, top="wall_frame = true")
    with pytest.raises(ValueError, match="markers.toml"):
        load_config(room)
    (tmp_path / "markers.toml").write_text("size_m = 0.16\n")
    with pytest.raises(ValueError, match="markers.toml"):
        load_config(room)
