"""Intrinsics guards: k3 fixed by default, coverage and tilt checks (synthetic board views)."""

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from ledroom import camcal  # noqa: E402

SIZE = (640, 480)
K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def view(board, tilt_deg: float, centre: tuple[float, float], dist_m: float = 0.5):
    """(corners (N,1,2), ids (N,1)) of the board centred at ``centre`` px, tilted about y."""
    pts3 = board.getChessboardCorners().astype(np.float64)
    pts3 = pts3 - pts3.mean(axis=0)
    rvec = np.array([0.0, np.radians(tilt_deg), 0.0])
    x = (centre[0] - K[0, 2]) / K[0, 0] * dist_m
    y = (centre[1] - K[1, 2]) / K[1, 1] * dist_m
    img, _ = cv2.projectPoints(pts3, rvec, np.array([x, y, dist_m]), K, None)
    ids = np.arange(len(pts3), dtype=np.int32).reshape(-1, 1)
    return img.astype(np.float32), ids


def test_frontal_centre_views_lack_coverage_and_tilt():
    board = camcal.make_board()
    gaps = camcal.coverage_gaps([view(board, 0, (320, 240))], board, SIZE)
    assert any("left edge" in g for g in gaps) and any("tilted" in g for g in gaps)


def test_spread_tilted_views_pass():
    board = camcal.make_board()
    spots = [(90, 70), (550, 70), (90, 410), (550, 410), (320, 240)]
    views = [view(board, 30 if n % 2 else -30, c) for n, c in enumerate(spots * 2)]
    assert camcal.coverage_gaps(views, board, SIZE) == []
    assert camcal.view_tilt_deg(*views[1], board, SIZE) > 20


def test_k3_is_fixed_unless_freed():
    board = camcal.make_board()
    spots = [(90, 70), (550, 70), (90, 410), (550, 410), (320, 240), (200, 300)]
    views = [view(board, t, c) for t in (-35, 25) for c in spots]
    assert camcal.calibrate_intrinsics(views, board, SIZE).dist[4] == 0.0
    assert abs(camcal.calibrate_intrinsics(views, board, SIZE).K[0, 0] - 500) < 25
    camcal.calibrate_intrinsics(views, board, SIZE, free_k3=True)  # runs
