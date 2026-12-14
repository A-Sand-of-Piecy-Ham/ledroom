"""Array positions come from camera pose files when they exist (owner request 2026-12-13)."""

import json

from ledroom.app import _apply_camera_poses


def test_pose_file_overrides_room_toml(cfg, tmp_path):
    name = cfg.arrays[0].name
    (tmp_path / "cameras").mkdir()
    doc = {"room_toml": {"position": [2.1, 0.6], "facing_deg": 98.1}}
    (tmp_path / "cameras" / f"{name}_pose.json").write_text(json.dumps(doc))
    (tmp_path / "cameras" / "bad_pose.json").write_text("{")
    logs = []
    out = _apply_camera_poses(cfg, str(tmp_path / "room.toml"), logs.append)
    assert out.arrays[0].position == (2.1, 0.6) and out.arrays[0].facing_deg == 98.1
    assert out.arrays[1:] == cfg.arrays[1:]  # no file: room.toml values kept
    assert len(logs) == 1


def test_bad_pose_file_is_ignored(cfg, tmp_path):
    name = cfg.arrays[0].name
    (tmp_path / "cameras").mkdir()
    (tmp_path / "cameras" / f"{name}_pose.json").write_text("{not json")
    logs = []
    out = _apply_camera_poses(cfg, str(tmp_path / "room.toml"), logs.append)
    assert out.arrays == cfg.arrays and "ignoring" in logs[0]
