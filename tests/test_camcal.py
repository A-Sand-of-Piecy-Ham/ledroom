"""ledroom.camcal on synthetic images: no camera, only cv2 (skipped without it)."""

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from ledroom import camcal  # noqa: E402
from ledroom.camcal import CamView, Marker  # noqa: E402

K = np.array([[600.0, 0, 320.0], [0, 600.0, 240.0], [0, 0, 1.0]])
DIST = np.zeros(5)
SIZE = 0.3


def render(markers, cam_pos, yaw, pitch):
    """640x480 grey image of ``markers`` seen by a camera with the given pose."""
    R = camcal.camera_rotation(yaw, pitch)
    t = -R @ np.asarray(cam_pos, dtype=float)
    rvec = cv2.Rodrigues(R)[0]
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = np.full((480, 640), 128, np.uint8)
    pad, side = 40, 200
    for m in markers:
        tile = np.full((side + 2 * pad,) * 2, 255, np.uint8)
        tile[pad : pad + side, pad : pad + side] = cv2.aruco.generateImageMarker(dic, m.id, side)
        dst, _ = cv2.projectPoints(camcal.marker_corners_world(m, SIZE), rvec, t, K, DIST)
        src = np.float32(
            [[pad, pad], [pad + side, pad], [pad + side, pad + side], [pad, pad + side]]
        )
        H = cv2.getPerspectiveTransform(src, dst.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(tile, H, (640, 480))
        mask = cv2.warpPerspective(np.full_like(tile, 255), H, (640, 480)) > 127
        img[mask] = warped[mask]
    return img


WALL = [
    Marker(0, (5.0, 1.3, 1.0), "wall", 180.0),
    Marker(1, (5.0, 2.0, 1.3), "wall", 180.0),
    Marker(2, (5.0, 2.7, 0.9), "wall", 180.0),
]


def check_pose(pose, pos, yaw, pitch, tol_m=0.02, tol_deg=1.0):
    assert np.linalg.norm(np.array(pose.position) - pos) < tol_m
    assert abs((pose.yaw_deg - yaw + 180) % 360 - 180) < tol_deg
    assert abs(pose.pitch_deg - pitch) < tol_deg


def test_camera_rotation_axes():
    R = camcal.camera_rotation(90.0, 0.0)
    assert np.allclose(R @ [0, 1, 0], [0, 0, 1])  # looking +y: world +y is camera forward
    assert np.allclose(R @ [1, 0, 0], [1, 0, 0])  # world +x is on the right


def test_wall_marker_corners():
    # Face points -x, top edge up: seen from inside the room, +y is to the viewer's left.
    c = camcal.marker_corners_world(Marker(0, (5.0, 2.0, 1.0), "wall", 180.0), 0.2)
    assert np.allclose(c[0], [5.0, 2.1, 1.1])  # top-left
    assert np.allclose(c[1], [5.0, 1.9, 1.1])  # top-right
    assert np.allclose(c[2], [5.0, 1.9, 0.9])  # bottom-right
    assert np.allclose(c[3], [5.0, 2.1, 0.9])  # bottom-left


def test_floor_marker_corners():
    c = camcal.marker_corners_world(Marker(3, (1.0, 1.0, 0.0), "floor", 90.0), 0.2)
    assert np.allclose(c[0], [0.9, 1.1, 0.0])  # top edge toward +y, seen from above
    assert np.allclose(c[2], [1.1, 0.9, 0.0])
    assert np.allclose(c[:, 2], 0.0)


def test_pose_from_several_wall_markers():
    pos, yaw, pitch = np.array([2.5, 2.0, 1.2]), 5.0, -3.0
    img = render(WALL, pos, yaw, pitch)
    det = camcal.detect_room_markers(img)
    assert sorted(det) == [0, 1, 2]
    pose = camcal.solve_pose(det, {m.id: m for m in WALL}, SIZE, K, DIST)
    check_pose(pose, pos, yaw, pitch)
    assert pose.reproj_px < 1.0
    assert pose.marker_ids == (0, 1, 2)
    mic_pos, facing = pose.mic_array()
    assert mic_pos == (round(pose.position[0], 3), round(pose.position[1], 3))
    assert facing == round(pose.yaw_deg, 1)


def test_pose_from_single_marker():
    pos, yaw, pitch = np.array([3.2, 1.5, 1.0]), 10.0, 0.0
    m = Marker(1, (5.0, 2.0, 1.0), "wall", 180.0)
    det = camcal.detect_room_markers(render([m], pos, yaw, pitch))
    pose = camcal.solve_pose(det, {1: m}, SIZE, K, DIST)
    # One marker constrains depth and rotation less tightly than several (seen: 3.4 cm, 0.8 deg).
    check_pose(pose, pos, yaw, pitch, tol_m=0.05, tol_deg=2.0)


def test_pose_from_floor_and_wall_markers():
    pos, yaw, pitch = np.array([2.0, 2.0, 1.5]), 0.0, -35.0
    ms = [Marker(3, (3.5, 2.0, 0.0), "floor", 90.0), Marker(4, (3.5, 2.6, 0.0), "floor", 0.0)]
    det = camcal.detect_room_markers(render(ms, pos, yaw, pitch))
    assert sorted(det) == [3, 4]
    pose = camcal.solve_pose(det, {m.id: m for m in ms}, SIZE, K, DIST)
    check_pose(pose, pos, yaw, pitch)


def test_unknown_markers_raise():
    with pytest.raises(ValueError):
        camcal.solve_pose({9: np.zeros((4, 2))}, {m.id: m for m in WALL}, SIZE, K, DIST)


def test_json_round_trip(tmp_path):
    pose = camcal.Pose((1.0, 2.0, 1.1), 12.5, -4.0, 0.3, (0, 2))
    camcal.save_pose(tmp_path / "p.json", "kinect", pose)
    assert camcal.load_pose(tmp_path / "p.json") == pose
    intr = camcal.Intrinsics(K, DIST, 0.4, (640, 480))
    camcal.save_intrinsics(tmp_path / "k.json", "kinect", intr)
    back = camcal.load_intrinsics(tmp_path / "k.json")
    assert np.allclose(back.K, K) and back.size == (640, 480)
    assert intr.hfov_deg() == pytest.approx(2 * math.degrees(math.atan(320 / 600)))


def test_coverage_perpendicular_is_one():
    a = CamView("a", 0.0, 0.0, 0.0, 90.0)
    b = CamView("b", 4.0, 4.0, -90.0, 90.0)
    q = camcal.coverage_quality([a, b], np.array([[4.0, 0.0]]))
    assert q[0] == pytest.approx(1.0)


def test_coverage_parallel_is_zero_and_single_view_is_zero():
    a = CamView("a", 0.0, 0.0, 0.0, 90.0)
    b = CamView("b", 1.0, 0.0, 0.0, 90.0)
    assert camcal.coverage_quality([a, b], np.array([[5.0, 0.0]]))[0] == pytest.approx(0.0)
    # (0, 3) is behind camera b's field of view: only one camera sees it.
    assert camcal.coverage_quality([a, b], np.array([[0.0, 3.0]]))[0] == 0.0
