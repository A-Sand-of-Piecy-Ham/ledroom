"""Error bars for ``camera-live --mode track``: how far a logged tag position can be trusted.

Everything here is a first-order (linearised) propagation of the corner detection noise
``px_sigma`` (pixels, default 0.5; measure it with ``--mode track`` on a still scene, see
``StaticNoise``). It ignores systematic error: a wrong marker survey, a wrong lens model or a
printed tag that is not the size entered. Those are what ``survey resolve --cv`` and the ruler
checks estimate; these numbers are only the random part.

Camera pose. The pose is the least-squares fit of the room markers' corners, so for corner
noise ``s`` px its parameter covariance (rotation vector r, translation t, six numbers) is
``(J^T J)^-1 s^2``, J being the projection Jacobian of the corners with respect to (r, t)
(``cv2.projectPoints``). Camera position sigma and optical-axis yaw/pitch sigma follow by a
numeric Jacobian of position = -R^T t and axis = R^T (0, 0, 1).

Tag. A tag of side ``a`` at camera-frame depth ``z`` is located by four corners of noise s:
its centre moves sideways by about ``z s / (2 f)`` (four corners average down by 2), and along
the ray by about ``0.71 z^2 s / (f a)``: the apparent size of the square, ``f a / z`` px,
changes by about ``s sqrt(2)`` px per side estimate, and z = f a / size. The 0.71 is a rough
constant, not a derived one (``unverified``: compare it with ``StaticNoise``). Room-frame
covariance is ``Jp cov6 Jp^T + R^T Sigma_tag R`` with p = R^T (t_tag - t_cam): the camera and
tag errors are taken as independent.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from ledroom import camcal

PX_SIGMA = 0.5  # default corner noise, px; replace with the StaticNoise measurement
RANGE_FACTOR = 0.71  # see the module doc; first-order simplification
STATIC_WINDOW_S = 5.0


def _rodrigues(vec):
    import cv2

    return cv2.Rodrigues(np.asarray(vec, float).reshape(3, 1))[0]


def pose_parameters(pose: camcal.Pose) -> tuple[np.ndarray, np.ndarray]:
    """(rvec, t): world-to-camera rotation vector and translation of a ``camcal.Pose``."""
    import cv2

    R = camcal.camera_rotation(pose.yaw_deg, pose.pitch_deg)
    return cv2.Rodrigues(R)[0].reshape(3), -R @ np.asarray(pose.position, float)


def camera_covariance(
    pose: camcal.Pose,
    markers: dict[int, camcal.Marker],
    size_m: float,
    K: np.ndarray,
    dist: np.ndarray,
    px_sigma: float = PX_SIGMA,
) -> np.ndarray | None:
    """6x6 covariance of (rvec, t) from the markers the pose used; None if it is singular."""
    import cv2

    ids = [i for i in pose.marker_ids if i in markers]
    if not ids:
        return None
    world = np.concatenate([camcal.marker_corners_world(markers[i], size_m) for i in ids])
    rvec, t = pose_parameters(pose)
    jac = cv2.projectPoints(world, rvec.reshape(3, 1), t.reshape(3, 1), K, dist)[1]
    J = jac[:, :6]
    try:
        return np.linalg.inv(J.T @ J) * px_sigma**2
    except np.linalg.LinAlgError:
        return None


def _numeric_jacobian(f, x: np.ndarray, h: float = 1e-6) -> np.ndarray:
    f0 = np.asarray(f(x), float)
    out = np.empty((f0.size, x.size))
    for k in range(x.size):
        dx = np.zeros_like(x)
        dx[k] = h
        out[:, k] = (np.asarray(f(x + dx), float) - f0) / h
    return out


def camera_sigmas(pose: camcal.Pose, cov6: np.ndarray) -> dict[str, float]:
    """1-sigma of camera position (x, y, z, m) and optical-axis yaw and pitch (deg)."""
    rvec, t = pose_parameters(pose)
    x0 = np.concatenate([rvec, t])

    def pos(x):
        return -_rodrigues(x[:3]).T @ x[3:]

    def axis(x):
        a = _rodrigues(x[:3]).T @ np.array([0.0, 0.0, 1.0])
        return [math.degrees(math.atan2(a[1], a[0])), math.degrees(math.asin(np.clip(a[2], -1, 1)))]

    cp = _numeric_jacobian(pos, x0)
    ca = _numeric_jacobian(axis, x0)
    sp = np.sqrt(np.diag(cp @ cov6 @ cp.T))
    sa = np.sqrt(np.diag(ca @ cov6 @ ca.T))
    return {"x": sp[0], "y": sp[1], "z": sp[2], "yaw_deg": sa[0], "pitch_deg": sa[1]}


def tag_camera_sigma(t_tag: np.ndarray, f_px: float, side_m: float, px_sigma: float) -> np.ndarray:
    """(sx, sy, sz) 1-sigma of a tag's camera-frame position, metres (see the module doc)."""
    z = float(t_tag[2])
    lateral = z * (px_sigma / 2.0) / f_px
    rng = RANGE_FACTOR * z * z * px_sigma / (f_px * side_m)
    return np.array([lateral, lateral, rng])


def tag_sigma(
    pose: camcal.Pose,
    cov6: np.ndarray,
    t_tag: np.ndarray,
    f_px: float,
    side_m: float,
    px_sigma: float = PX_SIGMA,
) -> np.ndarray:
    """(sx, sy, sz) 1-sigma of a tag's room position from camera pose and tag detection error."""
    rvec, t_cam = pose_parameters(pose)
    x0 = np.concatenate([rvec, t_cam])
    t_tag = np.asarray(t_tag, float)

    def p(x):
        return _rodrigues(x[:3]).T @ (t_tag - x[3:])

    Jp = _numeric_jacobian(p, x0)
    R = _rodrigues(rvec)
    st = tag_camera_sigma(t_tag, f_px, side_m, px_sigma)
    cov = Jp @ cov6 @ Jp.T + R.T @ np.diag(st**2) @ R
    return np.sqrt(np.diag(cov))


class StaticNoise:
    """Position scatter of each tag over a sliding window (default 5 s).

    On a tag that is not moving this is the measured version of the first-order numbers
    above: if the two differ by a lot, ``px_sigma`` is wrong. It includes any real motion.
    """

    def __init__(self, window_s: float = STATIC_WINDOW_S):
        self.window_s = window_s
        self._hist: dict[int, deque] = {}

    def add(self, tag: int, t: float, pos) -> np.ndarray | None:
        """Record a position at time ``t`` (s); return the per-axis std over the window.

        None until the window holds three samples.
        """
        h = self._hist.setdefault(tag, deque())
        h.append((t, np.asarray(pos, float)))
        while h and t - h[0][0] > self.window_s:
            h.popleft()
        if len(h) < 3:
            return None
        return np.std(np.array([p for _, p in h]), axis=0, ddof=1)
