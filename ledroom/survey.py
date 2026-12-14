"""Marker survey: solve where room markers are from many camera frames (bundle adjustment).

Room frame as everywhere else: metres, x/y on the floor, z up, angles degrees CCW from +x.

The owner states what they know (``config/survey.toml``, see ``config/survey.example.toml``):
for each marker its kind, which centre coordinates are fixed numbers, which are a shared
unknown plus an offset (``"MAX_X - 0.11"``), and which are free. Everything else is solved:

* unknowns: every frame's camera pose (rotation vector + translation, 6), every marker's free
  centre coordinates and one in-plane angle (a small roll for walls, the yaw for floor and
  ceiling markers), and the shared values (MAX_X, MAX_Y, H, the low-x wall's x ...);
* residuals: corner reprojection in pixels / ``px_sigma`` and, when a frame carries depth, the
  difference between a corner's predicted depth along the optical axis and the measured one,
  divided by ``depth_sigma(d) = 0.01 + 0.003 d^2`` m; both under a Huber loss; a weak prior
  keeps wall roll near zero;
* method: Levenberg-Marquardt with a finite-difference Jacobian that only re-evaluates the
  observations a parameter touches (the problem is sparse and small). Numpy only: cv2 is
  imported at call time, for undistortion and for the starting guess (IPPE).

The starting guess needs no marker with fully known coordinates: each frame's rotation comes
from the markers whose orientation is known (walls: normal and up) by consensus over IPPE's two
solutions; floor and ceiling markers get their yaw from those frames; then every translation
(camera centres, marker centres, shared values) is one linear least-squares solve with the
fixed coordinates as heavily weighted equations.
"""

from __future__ import annotations

import json
import math
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ledroom.camcal import Marker, marker_axes

HUBER = 1.5  # Huber threshold, in units of sigma
ROLL_SIGMA_DEG = 2.0  # prior on a wall marker's in-plane roll ("upright, give or take")
# prior on a wall line's turn off square: rooms are out of square by a degree or so (the
# owner's room: both y = 0 corners visibly over 90 deg, 2026-12-13)
WALL_SKEW_PRIOR_DEG = 2.0
PX_SIGMA = 0.5  # reprojection residual scale, px
# Priors keep the bias from soaking up pose error when the depth is unbiased (synthetic seeds
# 5-7: position error 2.4 cm with 0.2/0.2, back to the unbiased level with these). A Kinect v1
# is good to a few percent in scale and a few cm in offset after factory calibration.
DEPTH_SCALE_PRIOR = 0.03  # 1-sigma of the prior on the depth scale around 1
DEPTH_OFFSET_PRIOR_M = 0.03  # ... and of the depth offset around 0, metres
DEPTH_BIN_EDGES_M = (1.5, 2.5, 3.5)  # distance bins of the depth residual report
MIN_BIN_FOR_FIT = 8  # a bin needs this many corners to enter the sigma-curve fit
_HARD = 50.0  # weight of a fixed-coordinate equation in the starting linear solve
_LX = np.array([-1.0, 1.0, 1.0, -1.0])  # corner order TL, TR, BR, BL in (right, up) units
_LY = np.array([1.0, 1.0, -1.0, -1.0])
_NORMALS = {"wall": None, "floor": (0.0, 0.0, 1.0), "ceiling": (0.0, 0.0, -1.0)}


def depth_sigma(d: np.ndarray | float) -> np.ndarray | float:
    """Expected depth noise in metres at distance ``d`` (Kinect v1 grows with d squared)."""
    return 0.01 + 0.003 * np.square(d)


# --- depth at a marker: robust plane fit over its interior --------------------------------

PLANE_SHRINK = 0.85  # the polygon used is the marker quad scaled by this about its centre
PLANE_MIN_PIXELS = 30  # valid depth pixels needed inside the shrunk quad
PLANE_INLIER_SIGMAS = 2.0  # inlier band, in units of depth_sigma at the marker's median depth


@dataclass(frozen=True)
class PlaneFit:
    """A marker's depth plane: corner depths plus how good the fit was."""

    depths: np.ndarray  # (4,) metres along the optical axis at the corners; 0 = ray misses plane
    n_pixels: int  # valid depth pixels inside the shrunk polygon
    n_inliers: int
    rms_m: float  # RMS distance of the inliers from the plane
    normal: np.ndarray  # unit normal in the camera frame, pointing at the camera
    grad: np.ndarray | None = None  # (4, 2) d(corner depth)/d(pixel u, v), m per px


def _normalised(K: np.ndarray, dist: np.ndarray | None, pix: np.ndarray) -> np.ndarray:
    """Normalised image coordinates (x/z, y/z) of pixels (n, 2); cv2 only when distorted."""
    pix = np.asarray(pix, dtype=np.float64).reshape(-1, 2)
    if dist is not None and np.any(dist):
        import cv2

        out = cv2.undistortPoints(pix.reshape(-1, 1, 2), K, np.asarray(dist, float))
        return out.reshape(-1, 2)
    return np.column_stack([(pix[:, 0] - K[0, 2]) / K[0, 0], (pix[:, 1] - K[1, 2]) / K[1, 1]])


def _pixels_in_quad(quad: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(xs, ys) of the integer pixels whose centres lie inside the convex quad (4, 2)."""
    h, w = shape
    x0, y0 = np.maximum(np.floor(quad.min(axis=0)).astype(int), 0)
    x1 = min(int(np.ceil(quad[:, 0].max())) + 1, w)
    y1 = min(int(np.ceil(quad[:, 1].max())) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros(0, int), np.zeros(0, int)
    ys, xs = np.mgrid[y0:y1, x0:x1]
    area = 0.5 * np.sum(quad[:, 0] * np.roll(quad[:, 1], -1) - np.roll(quad[:, 0], -1) * quad[:, 1])
    sign = 1.0 if area >= 0 else -1.0
    inside = np.ones(xs.shape, bool)
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        cross = (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])
        inside &= cross * sign >= 0
    return xs[inside], ys[inside]


def _fit_plane_svd(P: np.ndarray) -> tuple[np.ndarray, float]:
    """Total-least-squares plane n . X = c through points (n, 3); n unit, c >= 0."""
    mean = P.mean(axis=0)
    n = np.linalg.svd(P - mean, full_matrices=False)[2][-1]
    c = float(n @ mean)
    if c < 0:
        n, c = -n, -c
    return n, c


def marker_plane_depths(
    depth_mm: np.ndarray,
    corners: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray | None = None,
    *,
    shrink: float = PLANE_SHRINK,
    min_pixels: int = PLANE_MIN_PIXELS,
    seed: int = 0,
) -> PlaneFit | None:
    """Depth at a marker's four corners from a plane fitted to its whole interior.

    Takes the registered depth (uint16 mm, 0 = none) inside the marker quad shrunk to
    ``shrink`` about its centre, back-projects those pixels with the RGB camera's
    intrinsics, fits a plane by RANSAC (3-point samples, inlier band ``PLANE_INLIER_SIGMAS``
    times ``depth_sigma``) refined by total least squares, and intersects the rays through the
    four (undistorted) corners with it. A marker is a flat sheet, so this averages the depth
    noise over hundreds of pixels instead of reading 25 pixels at each corner, and it does not
    depend on the corner pixel being registered exactly. None when fewer than ``min_pixels``
    pixels carry depth or fewer than half of them agree on a plane.
    """
    corners = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    quad = corners.mean(axis=0) + shrink * (corners - corners.mean(axis=0))
    xs, ys = _pixels_in_quad(quad, depth_mm.shape)
    z = depth_mm[ys, xs].astype(np.float64) / 1000.0
    ok = z > 0
    xs, ys, z = xs[ok], ys[ok], z[ok]
    if len(z) < min_pixels:
        return None
    xy = _normalised(K, dist, np.column_stack([xs, ys]))
    P = np.column_stack([xy * z[:, None], z])
    band = PLANE_INLIER_SIGMAS * float(depth_sigma(float(np.median(z))))
    rng = np.random.default_rng(seed)
    best = np.zeros(len(z), bool)
    for _ in range(80):
        s = P[rng.choice(len(z), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        inl = np.abs((P - s[0]) @ n) < band
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        return None
    n, c = _fit_plane_svd(P[best])
    for _ in range(2):  # re-collect the inliers around the refined plane
        inl = np.abs(P @ n - c) < band
        if inl.sum() < 3:
            break
        best = inl
        n, c = _fit_plane_svd(P[best])
    if best.sum() < max(20, len(z) // 2):
        return None
    rms = float(np.sqrt(np.mean((P[best] @ n - c) ** 2)))
    rays = np.column_stack([_normalised(K, dist, corners), np.ones(4)])
    den = rays @ n
    depths = np.where(den > 0.05, c / np.where(den > 0.05, den, 1.0), 0.0)
    # depth of the plane at a corner changes by this much per pixel the sample point moves:
    # the sensitivity of a corner's depth to a depth-to-colour registration error
    safe = np.where(den > 0.05, den, 1.0)
    grad = np.where(
        (den > 0.05)[:, None],
        -depths[:, None] * np.array([n[0] / K[0, 0], n[1] / K[1, 1]]) / safe[:, None],
        0.0,
    )
    return PlaneFit(depths, int(len(z)), int(best.sum()), rms, n, grad)


# --- the owner's constraints ----------------------------------------------------------


@dataclass(frozen=True)
class Coord:
    """One coordinate of a marker centre: a fixed number, ``shared + value``, or free."""

    value: float = 0.0
    shared: str | None = None
    free: bool = False
    check: bool = False  # free in the solve; the given value is only compared with the result


@dataclass(frozen=True)
class Ruler:
    """A length the owner measured with a ruler between two points on the markers.

    A point is a corner index 0-3 (TL, TR, BR, BL of the black square) or ``"c"`` (centre).
    With ``b`` left out the span is on marker ``a`` itself (default corners 0 to 1, one side):
    that tests only the printed size, which the solver takes as given, so it is a
    check of ``size_m`` and not of the solution. Two markers placed close together (a span
    under the ruler's length) test the solved positions.
    """

    a: int
    a_pt: int | str
    b: int
    b_pt: int | str
    length_m: float
    sigma_m: float = 0.002  # reading error of the ruler
    name: str = ""


@dataclass(frozen=True)
class MarkerSpec:
    """A marker's kind, orientation yaw (walls, fixed) and what is known of its centre."""

    id: int
    kind: str  # "wall", "floor" or "ceiling"
    yaw_deg: float
    coords: tuple[Coord, Coord, Coord]
    size_m: float | None = None  # measured side of this marker; None = the survey's size_m
    sigma_m: float | None = None  # soft-constraint sigma of this marker's given coordinates


SOFT_SIGMA_M = 0.005  # default sigma of a given coordinate or shared-value tie when soft, m

# Interior angle of each room corner = 90 + sum(sign * turn) over these wall lines, turns in
# degrees as in SurveyResult.walls (a y line y = g + k x turns atan k; an x line x = g + k y
# reports atan k, its direction being 90 - atan k). x = 0 is the reference and never turns.
_CORNER_LINES: dict[str, tuple[tuple[str, int], ...]] = {
    "(0,0)": (("y=0", -1),),
    "(MAX_X,0)": (("y=0", 1), ("x=MAX_X", 1)),
    "(MAX_X,MAX_Y)": (("x=MAX_X", -1), ("y=MAX_Y", -1)),
    "(0,MAX_Y)": (("y=MAX_Y", 1),),
}


@dataclass
class SurveySpec:
    """What the owner states about the room (config/survey.toml): marker sizes, constraints."""

    size_m: float  # side of the printed black square, room markers
    source_size_m: float  # side of the source tags (ids 20-25), nominal
    shared: dict[str, float]  # shared unknowns with a starting guess
    markers: dict[int, MarkerSpec]
    rulers: list[Ruler] = field(default_factory=list)
    soft_sigma_m: float = SOFT_SIGMA_M  # survey.toml top-level soft_sigma_m
    # measured interior corner angles, "(MAX_X,0)" -> (deg, sigma deg); survey.toml [[corner]]
    corners: dict[str, tuple[float, float]] = field(default_factory=dict)
    # prior sigma of a wall marker's yaw off its wall's normal (not flat on the wall); 0 = off
    mount_sigma_deg: float = 0.0

    def side(self, marker_id: int) -> float:
        """Side of a printed room marker: its own ``size_m`` if measured, else the default."""
        return self.markers[marker_id].size_m or self.size_m


_EXPR = re.compile(r"^\s*([A-Za-z_]\w*)\s*(?:([+-])\s*([0-9.]+))?\s*$")


def _parse_coord(v) -> Coord:
    if v is None:
        return Coord(free=True)
    if isinstance(v, (int, float)):
        return Coord(value=float(v))
    m = _EXPR.match(str(v))
    if not m:
        raise ValueError(f"coordinate {v!r}: want a number, NAME, NAME + c or NAME - c")
    off = float(m.group(3) or 0.0) * (-1.0 if m.group(2) == "-" else 1.0)
    return Coord(value=off, shared=m.group(1))


def _parse_point(v, default: int) -> int | str:
    if v is None:
        return default
    if v == "c" or (isinstance(v, int) and 0 <= v <= 3):
        return v
    raise ValueError(f'ruler point {v!r}: want 0, 1, 2, 3 (TL TR BR BL) or "c"')


def load_survey(path: Path | str) -> SurveySpec:
    """Read survey.toml. A marker key left out (x, y or z) is a free unknown.

    ``check = ["z"]`` on a marker keeps the given z for comparison only: the solver leaves it
    free and the report prints solved against given. ``[[ruler]]`` entries are lengths
    measured with a ruler (see ``Ruler``).
    """
    with open(path, "rb") as f:
        data = tomllib.load(f)
    shared = {k: float(v) for k, v in data.get("shared", {}).items()}
    markers: dict[int, MarkerSpec] = {}
    for m in data.get("marker", []):
        kind = m["kind"]
        if kind not in _NORMALS:
            raise ValueError(f"marker {m['id']}: kind must be wall, floor or ceiling")
        coords = [_parse_coord(m.get(a)) for a in "xyz"]
        for c in coords:
            if c.shared is not None and c.shared not in shared:
                raise ValueError(f"marker {m['id']}: {c.shared!r} is not in [shared]")
        for axis in m.get("check", []):
            a = "xyz".index(axis)
            if coords[a].free:
                raise ValueError(f"marker {m['id']}: check {axis!r} needs a given value")
            coords[a] = Coord(coords[a].value, coords[a].shared, free=True, check=True)
        markers[int(m["id"])] = MarkerSpec(
            int(m["id"]),
            kind,
            float(m.get("yaw_deg", 0.0)),
            tuple(coords),
            float(m["size_m"]) if "size_m" in m else None,
            float(m["sigma_m"]) if "sigma_m" in m else None,
        )
    rulers = []
    for r in data.get("ruler", []):
        a = int(r["a"])
        b = int(r.get("b", a))
        if a not in markers or b not in markers:
            raise ValueError(f"ruler {r}: marker ids must be in the survey")
        own = b == a and "b_pt" not in r
        rulers.append(
            Ruler(
                a,
                _parse_point(r.get("a_pt"), 0),
                b,
                _parse_point(r.get("b_pt"), 1 if own else 0),
                float(r["length_m"]),
                float(r.get("sigma_m", 0.002)),
                str(r.get("name", "")),
            )
        )
    corners: dict[str, tuple[float, float]] = {}
    for c in data.get("corner", []):
        at = "(" + str(c["at"]).strip("() ").replace(" ", "") + ")"
        if at not in _CORNER_LINES:
            raise ValueError(f"corner {c}: at must be one of {', '.join(_CORNER_LINES)}")
        corners[at] = (float(c["deg"]), float(c.get("sigma_deg", 1.0)))
    return SurveySpec(
        float(data.get("size_m", 0.15)),
        float(data.get("source_size_m", 0.10)),
        shared,
        markers,
        rulers,
        float(data.get("soft_sigma_m", SOFT_SIGMA_M)),
        corners,
        float(data.get("mount_sigma_deg", 0.0)),
    )


# --- inputs and outputs ---------------------------------------------------------------


@dataclass(frozen=True)
class Camera:
    """One camera's lens model for the survey: name, K and distortion."""

    name: str
    K: np.ndarray  # 3x3
    dist: np.ndarray  # distortion coefficients (zeros for none)


@dataclass
class Frame:
    """One view: raw pixel corners per marker id, and optionally depth at those corners."""

    camera: str
    corners: dict[int, np.ndarray]  # id -> (4, 2), TL TR BR BL
    depth: dict[int, np.ndarray] | None = None  # id -> (4,) metres along the optical axis; 0 = none
    depth_info: dict[int, dict] | None = (
        None  # id -> {"valid", "inliers", "rms_mm"} of the plane fit
    )
    image: str | None = None  # archived keyframe JPEG, relative to the config directory
    depth_png: str | None = None  # archived 16-bit depth PNG (mm), same base
    sigma_px: dict[int, np.ndarray] | None = None  # id -> (4,) corner sigma, px; None = default
    n_avg: int = 1  # stationary frames averaged into this keyframe


# Camera counts as still when the mean corner motion stays under this, px. 2 px, not 0.5:
# a hand-held camera jitters a few px, and at 0.5 only a camera resting on something passed
# (one keyframe in a 3-minute Pi survey, 2026-12-12). The jitter that passes is not lost:
# corner_sigma keeps it per keyframe, so a shaky keyframe weighs less in the solve.
STILL_PX = 2.0
STILL_S = 0.5  # ... for this long, s
SIGMA_FLOOR_PX = 0.1  # the corner sigma of an averaged keyframe never goes below this, px
MAX_SIGMA_ANGLE_DEG = 70.0  # 1/cos(view angle) is capped at this angle


def corner_sigma(
    samples: list[np.ndarray], angle_deg: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Average ``samples`` ((4, 2) corners of one marker over N still frames) and give sigmas.

    Per-corner sigma is the empirical standard deviation over the N frames divided by sqrt(N),
    floored at ``SIGMA_FLOOR_PX`` (N small or the detector quantising makes the empirical value
    optimistic), then divided by cos of the view angle: a marker seen obliquely constrains
    the position along its normal worse.
    """
    s = np.asarray(samples, float)
    n = len(s)
    mean = s.mean(axis=0)
    std = np.sqrt(s.var(axis=0, ddof=1).mean(axis=1)) if n > 1 else np.zeros(4)
    sig = np.maximum(std / math.sqrt(n), SIGMA_FLOOR_PX)
    cosang = math.cos(math.radians(min(max(angle_deg, 0.0), MAX_SIGMA_ANGLE_DEG)))
    return mean, sig / cosang


class StillGate:
    """Emit an averaged observation once the camera has been still for ``seconds``.

    ``add(t, room, extra)`` takes one frame's marker corners (id -> (4, 2)) and any payload
    (the depth image). It returns ``None`` until the window of frames with the same marker set
    spans ``seconds`` and its mean corner motion about the window mean is under ``max_px``;
    then it returns ``(room_samples, extras)``, lists with one entry per frame, and restarts.
    """

    def __init__(self, max_px: float = STILL_PX, seconds: float = STILL_S):
        self.max_px, self.seconds = max_px, seconds
        self.win: list[tuple[float, dict[int, np.ndarray], object]] = []

    def add(self, t, room, extra=None):
        if not room:
            self.win = []
            return None
        if self.win and set(self.win[-1][1]) != set(room):
            # A marker that drops in or out for a frame should not restart the wait: keep
            # the markers seen throughout, if two remain, and narrow the window to them.
            common = set(self.win[-1][1]) & set(room)
            if len(common) >= 2:
                self.win = [(t0, {i: r[i] for i in common}, x) for t0, r, x in self.win]
                room = {i: room[i] for i in common}
            else:
                self.win = []
        self.win.append((t, {i: np.asarray(c, float) for i, c in room.items()}, extra))
        while len(self.win) > 1 and not self._still():
            self.win.pop(0)  # drop the oldest until the rest is still
        if len(self.win) >= 3 and self.win[-1][0] - self.win[0][0] >= self.seconds:
            out = ([w[1] for w in self.win], [w[2] for w in self.win])
            self.win = []
            return out
        return None

    def _still(self) -> bool:
        ids = list(self.win[0][1])
        mean = {i: np.mean([w[1][i] for w in self.win], axis=0) for i in ids}
        motion = np.mean(
            [np.linalg.norm(w[1][i] - mean[i], axis=1).mean() for w in self.win for i in ids]
        )
        return bool(motion < self.max_px)


@dataclass
class SurveyResult:
    """The solved survey: marker positions, shared unknowns with their sigmas, and fit quality."""

    markers: dict[int, Marker]
    shared: dict[str, float]
    shared_sigma: dict[str, float]
    rms_px: dict[int, float]  # per marker, reprojection RMS over its corners
    sigma_m: dict[int, tuple[float, float, float]]  # 1-sigma of the centre, x y z
    cov_xy: dict[int, np.ndarray]  # 2x2 covariance of the centre's x, y (m^2)
    unseen: list[int]  # spec markers never detected (or only in dropped frames)
    frame_poses: list[tuple[np.ndarray, np.ndarray] | None]  # per input frame: (R, t) world->cam
    rms_all_px: float
    depth_rms_m: float
    iterations: int
    dropped_frames: list[int] = field(default_factory=list)
    depth_scale: float = 1.0  # corrected depth = scale * measured + offset (1, 0 = not fitted)
    depth_offset_m: float = 0.0
    depth_scale_sigma: float | None = None  # None when the bias was not fitted
    depth_offset_sigma: float | None = None
    depth_bins: list[DepthBin] = field(default_factory=list)
    depth_sigma_fit: tuple[float, float] | None = None  # (a, b) of a + b d^2, metres
    checks: list[CheckRow] = field(default_factory=list)
    rulers: list[RulerRow] = field(default_factory=list)
    obs_chi2: list[tuple[int, int, float, int]] = field(default_factory=list)
    # (input frame index, marker id, chi2, dof) per observation of the final solve
    dropped_obs: dict[int, int] = field(default_factory=dict)  # marker id -> observations dropped
    n_keyframes: dict[int, int] = field(default_factory=dict)  # marker id -> keyframes using it
    weak: list[int] = field(default_factory=list)  # marker ids seen in a single keyframe
    variance_factor: float = 1.0  # covariance was scaled by this (chi2 / dof, at least 1)
    constraints: list[ConstraintRow] = field(default_factory=list)  # soft solves only
    registration_px: tuple[float, float] | None = None  # solved depth-to-colour shift (dx, dy)
    registration_sigma_px: tuple[float, float] | None = None
    intrinsics: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    # camera -> {"fx": (value, sigma), "fy", "cx", "cy", "k1", "k2"}, refined solves only
    walls: dict[str, tuple[float, float]] = field(default_factory=dict)
    # wall line ("y=0", "x=MAX_X", ...) -> (degrees it turns off square, sigma); x=0 is the
    # reference and not listed. A y line turns CCW for +, an x line CW (see _Problem).


@dataclass(frozen=True)
class ConstraintRow:
    """How far the solve moved one soft-constrained coordinate from what was given."""

    marker: int
    axis: str  # "x", "y" or "z"
    kind: str  # "fixed" (given coordinate) or "shared" (offset from the shared value)
    residual_m: float  # solved minus given (fixed) or own offset (shared)
    sigma_m: float  # the prior's sigma


@dataclass(frozen=True)
class DepthBin:
    """Depth residuals (predicted minus corrected measured) of corners in one distance bin."""

    lo_m: float
    hi_m: float
    count: int
    mean_d_m: float  # mean measured distance of the bin's corners
    mean_mm: float
    rms_mm: float
    assumed_mm: float  # depth_sigma at the bin's mean distance


@dataclass(frozen=True)
class CheckRow:
    """A coordinate marked ``check``: solved against the given value."""

    marker: int
    axis: str
    solved: float
    given: float
    sigma: float  # 1-sigma of (solved - given) from the covariance

    @property
    def diff(self) -> float:
        return self.solved - self.given


@dataclass(frozen=True)
class RulerRow:
    """A ruler length against the solved geometry's prediction."""

    label: str
    predicted_m: float
    sigma_m: float  # of the prediction, from the covariance
    measured_m: float
    measured_sigma_m: float
    note: str = ""

    @property
    def diff(self) -> float:
        return self.predicted_m - self.measured_m

    @property
    def sigmas(self) -> float:
        """Difference over the combined sigma of prediction and ruler reading."""
        return self.diff / max(math.hypot(self.sigma_m, self.measured_sigma_m), 1e-9)


# --- rotation helpers -----------------------------------------------------------------


def _rodrigues(rv: np.ndarray) -> np.ndarray:
    """Rotation matrices (n, 3, 3) from rotation vectors (n, 3)."""
    th = np.linalg.norm(rv, axis=1)
    small = th < 1e-9
    k = rv / np.where(small, 1.0, th)[:, None]
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = np.zeros_like(kx)
    Kx = np.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], axis=1).reshape(-1, 3, 3)
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    R = np.eye(3) + s * Kx + (1.0 - c) * (Kx @ Kx)
    if small.any():
        sk = np.stack([z, -rv[:, 2], rv[:, 1], rv[:, 2], z, -rv[:, 0], -rv[:, 1], rv[:, 0], z], 1)
        R[small] = np.eye(3) + sk.reshape(-1, 3, 3)[small]
    return R


def _angle(A: np.ndarray, B: np.ndarray) -> float:
    """Rotation angle between two rotation matrices, radians."""
    return math.acos(min(1.0, max(-1.0, (np.trace(A.T @ B) - 1.0) / 2.0)))


def _mean_rotation(Rs: list[np.ndarray]) -> np.ndarray:
    U, _, Vt = np.linalg.svd(sum(Rs))
    D = np.diag([1.0, 1.0, np.linalg.det(U @ Vt)])
    return U @ D @ Vt


def _base_axes(spec: MarkerSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, up, normal) of a marker at zero roll; floor and ceiling at yaw 0."""
    yaw = spec.yaw_deg if spec.kind == "wall" else 0.0
    return marker_axes(Marker(spec.id, (0.0, 0.0, 0.0), spec.kind, yaw))


def _undistort(cam: Camera, pix: np.ndarray) -> np.ndarray:
    pix = np.asarray(pix, dtype=np.float64).reshape(4, 2)
    if not np.any(cam.dist):
        return pix
    import cv2

    out = cv2.undistortPoints(pix.reshape(-1, 1, 2), cam.K, cam.dist, P=cam.K)
    return out.reshape(4, 2)


# --- starting guess -------------------------------------------------------------------


def _ippe(pix: np.ndarray, K: np.ndarray, size: float):
    """IPPE's solutions for one marker: list of (R_cm, t_cm, reprojection error), best first."""
    import cv2

    h = size / 2.0
    local = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        local, pix.reshape(4, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    out = [
        (cv2.Rodrigues(r)[0], t.reshape(3), float(e))
        for r, t, e in zip(rvecs, tvecs, np.ravel(errs), strict=True)
    ]
    return sorted(out, key=lambda s: s[2])


def _initial_guess(spec, cams, frames, pix_u):
    """Per-frame rotation and a linear solve for translations.

    Returns (Rcw {frame: R}, phi {marker: angle}, centre {marker: xyz}, camera centre
    {frame: xyz}, shared {name: value}); frames that cannot be placed are left out.
    """
    sols = {  # (frame, marker) -> IPPE solutions
        (f, i): _ippe(pix_u[f][i], cams[fr.camera].K, spec.side(i))
        for f, fr in enumerate(frames)
        for i in pix_u[f]
    }
    orient: dict[int, np.ndarray] = {}
    for i, ms in spec.markers.items():
        if ms.kind == "wall":
            r, u, n = _base_axes(ms)
            orient[i] = np.column_stack([r, u, n])
    Rcw: dict[int, np.ndarray] = {}
    phi: dict[int, float] = {i: 0.0 for i in spec.markers}
    for _ in range(4):
        for f in range(len(frames)):
            if f in Rcw:
                continue
            ids = [i for i in pix_u[f] if i in orient]
            cands = [(i, s[0] @ orient[i].T, s[2]) for i in ids for s in sols[(f, i)]]
            if not cands:
                continue
            best, best_score = None, math.inf
            for i, Rc, err in cands:
                score = err * 1e-3  # tie-break by reprojection error
                for j in ids:
                    if j != i:
                        score += min(_angle(Rc, c[1]) for c in cands if c[0] == j)
                if score < best_score:
                    best, best_score = Rc, score
            near = [
                c[1]
                for i in ids
                for c in [min((c for c in cands if c[0] == i), key=lambda c: _angle(c[1], best))]
                if _angle(c[1], best) < math.radians(20)
            ]
            Rcw[f] = _mean_rotation(near)
        for i, ms in spec.markers.items():
            if i in orient or ms.kind == "wall":
                continue
            want = np.array(_NORMALS[ms.kind])
            ups = []
            for f in Rcw:
                if i in pix_u[f]:
                    pick = max(sols[(f, i)], key=lambda s: float((Rcw[f].T @ s[0])[:, 2] @ want))
                    ups.append((Rcw[f].T @ pick[0])[:, 1])
            if ups:
                up = np.mean(ups, axis=0)
                yaw = math.atan2(up[1], up[0])
                p = yaw if want[2] > 0 else -yaw
                phi[i] = p
                r, u, n = marker_axes(Marker(i, (0, 0, 0), ms.kind, 0.0, math.degrees(p)))
                orient[i] = np.column_stack([r, u, n])
    # translations: one linear least-squares solve
    seen = sorted({i for f in Rcw for i in pix_u[f] if i in orient})
    fidx = {f: k for k, f in enumerate(sorted(Rcw))}
    midx = {i: len(fidx) + k for k, i in enumerate(seen)}
    names = sorted(spec.shared)
    sidx = {n: len(fidx) + len(midx) + k for k, n in enumerate(names)}
    nv = len(fidx) + len(midx) + len(names)
    rows, rhs = [], []
    for f in Rcw:
        for i in pix_u[f]:
            if i not in midx:
                continue
            pred = Rcw[f] @ orient[i]
            sol = min(sols[(f, i)], key=lambda s: _angle(s[0], pred))
            d = Rcw[f].T @ sol[1]
            for a in range(3):  # c_m - C_f = d
                rows.append((a, midx[i], fidx[f], None, 1.0))
                rhs.append(d[a])
    for i in seen:
        for a, c in enumerate(spec.markers[i].coords):
            if c.free:
                continue
            if c.shared is None:
                rows.append((a, midx[i], None, None, _HARD))
                rhs.append(c.value * _HARD)
            else:
                rows.append((a, midx[i], None, sidx[c.shared], 1.0))
                rhs.append(c.value)
    # variables are 3-vectors per frame / marker, scalars per shared: build per-axis systems
    cams_c: dict[int, np.ndarray] = {}
    cen: dict[int, np.ndarray] = {}
    sh = dict(spec.shared)
    A = np.zeros((len(rows) + len(names), nv))
    b = np.zeros(len(rows) + len(names))
    x = np.zeros((3, nv))
    for a in range(3):
        A[:] = 0.0
        b[:] = 0.0
        r = 0
        for (ax, mi, fi, si, w), val in zip(rows, rhs, strict=True):
            if ax != a:
                continue
            A[r, mi] = w
            if fi is not None:
                A[r, fi] = -w
                b[r] = val
            elif si is not None:
                A[r, si] = -w
                b[r] = val
            else:
                b[r] = val
            r += 1
        for n in names:  # a weak pull toward the guess, only along the axis that uses it
            A[r, sidx[n]] = 0.01
            b[r] = 0.01 * spec.shared[n]
            r += 1
        sol, *_ = np.linalg.lstsq(A[:r], b[:r], rcond=None)
        x[a] = sol
    for f, k in fidx.items():
        cams_c[f] = x[:, k]
    for i, k in midx.items():
        cen[i] = x[:, k]
    # a shared value is the same variable on all three axes: take it from the axis that
    # the markers using it actually constrain
    for n in names:
        votes = []
        for i in seen:
            for a, c in enumerate(spec.markers[i].coords):
                if c.shared == n and not c.free:
                    votes.append(cen[i][a] - c.value)
        if votes:
            sh[n] = float(np.mean(votes))
    return Rcw, phi, cen, cams_c, sh


# --- the problem ----------------------------------------------------------------------


class _Problem:
    """Index bookkeeping, residuals and Jacobian of the survey."""

    def __init__(
        self,
        spec,
        cams,
        frames,
        pix_u,
        depth,
        init,
        px_sigma,
        depth_bias=False,
        soft=False,
        register=False,
        refine=False,
        walls=True,
    ):
        Rcw, phi0, cen0, camc, shared0 = init
        self.spec, self.px_sigma = spec, px_sigma
        self.extra_prior: list[tuple[int, float]] = []  # (param index, sigma) around its start
        # soft constraints: (param index, prior centre, sigma, marker id, axis)
        self.soft_rows: list[tuple[int, float, float, int, int]] = []
        self.fids = sorted(Rcw)  # frames in the problem
        fpos = {f: k for k, f in enumerate(self.fids)}
        self.mids = sorted({i for f in self.fids for i in pix_u[f] if i in cen0})
        mpos = {i: k for k, i in enumerate(self.mids)}
        self.snames = sorted(spec.shared)
        F, S, M = len(self.fids), len(self.snames), len(self.mids)
        npar = 6 * F + S
        self.c_const = np.zeros((M, 3))
        self.c_sidx = -np.ones((M, 3), int)
        self.c_free = -np.ones((M, 3), int)
        self.phi_idx = np.zeros(M, int)
        self.roll_prior = np.zeros(M, bool)
        p0 = list(np.zeros(6 * F))
        for f in self.fids:
            rv = _rotvec(Rcw[f])
            t = -Rcw[f] @ camc[f]
            k = fpos[f]
            p0[6 * k : 6 * k + 3] = rv
            p0[6 * k + 3 : 6 * k + 6] = t
        p0 += [shared0[n] for n in self.snames]
        right0, up0, n0 = [], [], []
        self.half = np.zeros(M)
        for i in self.mids:
            ms, k = spec.markers[i], mpos[i]
            r, u, n = _base_axes(ms)
            right0.append(r), up0.append(u), n0.append(n)
            self.half[k] = spec.side(i) / 2.0
            for a, c in enumerate(ms.coords):
                if c.free:
                    self.c_free[k, a] = npar
                    p0.append(float(cen0[i][a]))
                    npar += 1
                elif c.shared is None:
                    if soft:  # a free coordinate pulled to the given value
                        self.c_free[k, a] = npar
                        self.soft_rows.append(
                            (npar, c.value, ms.sigma_m or spec.soft_sigma_m, i, a)
                        )
                        p0.append(c.value)
                        npar += 1
                    else:
                        self.c_const[k, a] = c.value
                else:
                    self.c_const[k, a] = c.value
                    self.c_sidx[k, a] = 6 * F + self.snames.index(c.shared)
                    if soft:  # shared value plus a small own offset, pulled to 0
                        self.c_free[k, a] = npar
                        self.soft_rows.append((npar, 0.0, ms.sigma_m or spec.soft_sigma_m, i, a))
                        p0.append(0.0)
                        npar += 1
            self.phi_idx[k] = npar
            p0.append(float(phi0.get(i, 0.0)))
            npar += 1
            self.roll_prior[k] = ms.kind == "wall"
        # Wall lines. A given x or y is a distance from a wall line keyed (axis, shared name):
        # (0, None) is the x = 0 wall, (1, "MAX_Y") the y = MAX_Y wall. Rooms are seldom
        # square, so every line but x = 0 (which fixes the frame's rotation) gets a slope k:
        # on an x line x = given + k * y (pivot y = 0), on a y line y = given + k * x
        # (pivot x = 0). MAX_X is then the high-x wall's x at y = 0, MAX_Y the far wall's y at
        # x = 0. A wall marker turns with its own wall. The prior keeps k near square.
        self.line_param: dict[tuple[int, str | None], int] = {}
        self.c_line = -np.ones((M, 2), int)  # slope param of a given x / y; -1 = square
        self.own_line = -np.ones(M, int)  # slope param of a wall marker's own wall
        self.own_axis = np.zeros(M, int)
        for i in self.mids if walls else []:
            ms, k = spec.markers[i], mpos[i]
            for a in (0, 1):
                c = ms.coords[a]
                key = (a, c.shared)
                if key == (0, None) or (c.free and not c.check):
                    continue
                if key not in self.line_param:
                    self.line_param[key] = npar
                    p0.append(0.0)
                    self.extra_prior.append((npar, math.tan(math.radians(WALL_SKEW_PRIOR_DEG))))
                    npar += 1
                if not c.free:
                    self.c_line[k, a] = self.line_param[key]
            if ms.kind == "wall":
                axis = 0 if abs(math.cos(math.radians(ms.yaw_deg))) > 0.5 else 1
                self.own_axis[k] = axis
                self.own_line[k] = self.c_line[k, axis]
        # measured corner angles: (target deg, sigma deg, [(slope param, sign)]); a corner whose
        # wall lines are not all in the problem cannot be held and is an error
        self.corner_rows: list[tuple[float, float, list[tuple[int, int]]]] = []
        names = {_line_name(key): j for key, j in self.line_param.items()}
        for at, (deg, sd) in spec.corners.items() if walls else []:
            missing = [n for n, _ in _CORNER_LINES[at] if n not in names]
            if missing:
                raise ValueError(f"corner {at}: no marker gives a coordinate on {missing}")
            self.corner_rows.append((deg, sd, [(names[n], s) for n, s in _CORNER_LINES[at]]))
        # mount yaw: a wall marker not flat on its wall faces a little off the wall's normal;
        # one angle each about z, prior spec.mount_sigma_deg (0 = off, the markers lie flat)
        self.mount_idx = -np.ones(M, int)
        if spec.mount_sigma_deg > 0:
            for i in self.mids:
                if spec.markers[i].kind == "wall":
                    self.mount_idx[mpos[i]] = npar
                    p0.append(0.0)
                    self.extra_prior.append((npar, math.radians(spec.mount_sigma_deg)))
                    npar += 1
        self.s_idx = self.b_idx = -1  # depth scale and offset: corrected = s * measured + b
        if depth_bias:
            self.s_idx, self.b_idx = npar, npar + 1
            p0 += [1.0, 0.0]
            npar += 2
        self.reg_idx = -1  # depth-to-colour registration shift (dx, dy), px
        if register:
            self.reg_idx = npar
            p0 += [0.0, 0.0]
            self.extra_prior += [(npar, REG_PRIOR_PX), (npar + 1, REG_PRIOR_PX)]
            npar += 2
        self.cam_names = sorted({frames[f].camera for f in self.fids}) if refine else []
        self.intr_idx: dict[str, int] = {}  # camera -> first of its (fx, fy, cx, cy, k1, k2)
        self.dfix: dict[str, np.ndarray] = {}  # camera -> (k3, p1, p2), not refined
        for name in self.cam_names:
            cam = cams[name]
            dd = np.zeros(5)
            dd[: min(5, len(cam.dist))] = np.asarray(cam.dist, float).ravel()[:5]
            self.intr_idx[name] = npar
            self.dfix[name] = np.array([dd[4], dd[2], dd[3]])
            p0 += [cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2], dd[0], dd[1]]
            sig = [INTR_F_PRIOR_FRAC * cam.K[0, 0], INTR_F_PRIOR_FRAC * cam.K[1, 1]]
            sig += [INTR_C_PRIOR_PX] * 2 + [INTR_K_PRIOR] * 2
            self.extra_prior += [(npar + j, s) for j, s in enumerate(sig)]
            npar += 6
        self.p0 = np.array(p0, dtype=float)
        self.right0, self.up0, self.n0 = map(np.array, (right0, up0, n0))
        self.nxr0 = np.cross(self.n0, self.right0)
        self.nxu0 = np.cross(self.n0, self.up0)
        # observations
        o_f, o_m, pix, dep, fx, fy, cx, cy, sig = [], [], [], [], [], [], [], [], []
        grad, raw, o_cam = [], [], []
        for f in self.fids:
            K = cams[frames[f].camera].K
            for i in pix_u[f]:
                if i not in mpos:
                    continue
                g = ((frames[f].depth_info or {}).get(i) or {}).get("grad")
                grad.append(np.zeros((4, 2)) if g is None else np.asarray(g, float))
                raw.append(np.asarray(frames[f].corners[i], float).reshape(4, 2))
                o_cam.append(frames[f].camera)
                own = (frames[f].sigma_px or {}).get(i)
                sig.append(px_sigma * np.ones(4) if own is None else np.asarray(own, float))
                o_f.append(fpos[f]), o_m.append(mpos[i]), pix.append(pix_u[f][i])
                dep.append(depth[f].get(i, np.zeros(4)) if depth[f] else np.zeros(4))
                fx.append(K[0, 0]), fy.append(K[1, 1]), cx.append(K[0, 2]), cy.append(K[1, 2])
        self.o_f, self.o_m = np.array(o_f), np.array(o_m)
        self.o_pix, self.o_dep = np.array(pix), np.array(dep, dtype=float)
        self.o_grad = np.array(grad, dtype=float).reshape(-1, 4, 2)
        self.o_raw = np.array(raw, dtype=float).reshape(-1, 4, 2)
        self.o_cam = np.array(o_cam)
        self.o_k = np.array([fx, fy, cx, cy]).T
        self.o_sig = np.array(sig, dtype=float).reshape(-1, 4)  # corner sigma, px, per obs
        self.n_obs, self.npar, self.F = len(o_f), npar, F
        # which observations each parameter touches
        by_f = [np.flatnonzero(self.o_f == k) for k in range(F)]
        by_m = [np.flatnonzero(self.o_m == k) for k in range(M)]
        self.aff: list[np.ndarray] = [None] * npar  # type: ignore[list-item]
        for k in range(F):
            for j in range(6):
                self.aff[6 * k + j] = by_f[k]
        for s, name in enumerate(self.snames):
            users = [
                mpos[i]
                for i in self.mids
                if any(c.shared == name and not c.free for c in spec.markers[i].coords)
            ]
            self.aff[6 * F + s] = (
                np.concatenate([by_m[k] for k in users]) if users else np.zeros(0, int)
            )
        for k in range(M):
            for a in range(3):
                if self.c_free[k, a] >= 0:
                    self.aff[self.c_free[k, a]] = by_m[k]
            self.aff[self.phi_idx[k]] = by_m[k]
            if self.mount_idx[k] >= 0:
                self.aff[self.mount_idx[k]] = by_m[k]
        for j in self.line_param.values():
            users = np.flatnonzero((self.c_line == j).any(axis=1) | (self.own_line == j))
            self.aff[j] = (
                np.concatenate([by_m[k] for k in users]) if len(users) else np.zeros(0, int)
            )
        if self.s_idx >= 0:
            with_depth = np.flatnonzero((self.o_dep > 0).any(axis=1))
            self.aff[self.s_idx] = self.aff[self.b_idx] = with_depth
        if self.reg_idx >= 0:
            sloped = np.flatnonzero(
                ((self.o_dep > 0) & (np.abs(self.o_grad).sum(axis=2) > 0)).any(1)
            )
            self.aff[self.reg_idx] = self.aff[self.reg_idx + 1] = sloped
        for name, j0 in self.intr_idx.items():
            for j in range(6):
                self.aff[j0 + j] = np.flatnonzero(self.o_cam == name)
        # prior centre: the roll prior pulls to 0, the depth scale to 1, intrinsics to the fit
        self.pc = np.zeros(npar)
        if self.s_idx >= 0:
            self.pc[self.s_idx] = 1.0
        for idx, _ in self.extra_prior:
            self.pc[idx] = self.p0[idx]
        for idx, centre, _, _, _ in self.soft_rows:
            self.pc[idx] = centre

    # -- model --
    def corners_world(self, p, mk):
        """(n, 4, 3) world corners (TL TR BR BL) of the markers with indices ``mk``."""
        cen = self.centres(p)[mk]
        ph = p[self.phi_idx[mk]]
        c, s = np.cos(ph)[:, None], np.sin(ph)[:, None]
        right = self.right0[mk] * c + self.nxr0[mk] * s
        up = self.up0[mk] * c + self.nxu0[mk] * s
        if self.line_param or (self.mount_idx >= 0).any():  # a wall marker turns about z
            al = self.wall_turn(p)[mk]
            ca, sa = np.cos(al)[:, None], np.sin(al)[:, None]
            right = np.stack(
                [
                    right[:, 0] * ca[:, 0] - right[:, 1] * sa[:, 0],
                    right[:, 0] * sa[:, 0] + right[:, 1] * ca[:, 0],
                    right[:, 2],
                ],
                axis=1,
            )
            up = np.stack(
                [
                    up[:, 0] * ca[:, 0] - up[:, 1] * sa[:, 0],
                    up[:, 0] * sa[:, 0] + up[:, 1] * ca[:, 0],
                    up[:, 2],
                ],
                axis=1,
            )
        h = self.half[mk][:, None, None]
        return cen[:, None, :] + h * (
            _LX[None, :, None] * right[:, None, :] + _LY[None, :, None] * up[:, None, :]
        )

    def centres(self, p):
        sidx = np.maximum(self.c_sidx, 0)
        c = self.c_const + np.where(self.c_sidx >= 0, p[sidx], 0.0)
        c = c + np.where(self.c_free >= 0, p[np.maximum(self.c_free, 0)], 0.0)
        if not self.line_param:
            return c
        # given x on an x line: x = gx + kx * y; given y on a y line: y = gy + ky * x;
        # both given is the corner of two lines (k = 0 where that coordinate is not given)
        kx = np.where(self.c_line[:, 0] >= 0, p[np.maximum(self.c_line[:, 0], 0)], 0.0)
        ky = np.where(self.c_line[:, 1] >= 0, p[np.maximum(self.c_line[:, 1], 0)], 0.0)
        x, y = c[:, 0].copy(), c[:, 1].copy()
        det = 1.0 - kx * ky
        c[:, 0] = (x + kx * y) / det
        c[:, 1] = (y + ky * x) / det
        return c

    def wall_turn(self, p):
        """(M,) radians each wall marker turns about z with its own wall (0 = as stated).

        A y line y = g + k x turns by +atan k; an x line x = g + k y by -atan k. A fitted mount
        yaw adds on top.
        """
        k = np.where(self.own_line >= 0, p[np.maximum(self.own_line, 0)], 0.0)
        mount = np.where(self.mount_idx >= 0, p[np.maximum(self.mount_idx, 0)], 0.0)
        return np.where(self.own_axis == 1, np.arctan(k), -np.arctan(k)) + mount

    def resid(self, p, idx):
        """(len(idx), 12) normalised residuals: 8 reprojection, 4 depth."""
        fk, mk = self.o_f[idx], self.o_m[idx]
        pf = p[: 6 * self.F].reshape(-1, 6)[fk]
        R, t = _rodrigues(pf[:, :3]), pf[:, 3:]
        W = self.corners_world(p, mk)
        Xc = np.einsum("nij,nkj->nki", R, W) + t[:, None, :]
        z = np.maximum(Xc[..., 2], 1e-3)
        if self.intr_idx:  # refined intrinsics: project with the distortion, compare raw pixels
            q = np.array([p[self.intr_idx[c] : self.intr_idx[c] + 6] for c in self.o_cam[idx]])
            df = np.array([self.dfix[c] for c in self.o_cam[idx]])
            x, y = Xc[..., 0] / z, Xc[..., 1] / z
            r2 = x * x + y * y
            k1, k2, k3 = q[:, 4:5], q[:, 5:6], df[:, 0:1]
            p1, p2 = df[:, 1:2], df[:, 2:3]
            rad = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
            xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            u = q[:, 0:1] * xd + q[:, 2:3]
            v = q[:, 1:2] * yd + q[:, 3:4]
            tgt = self.o_raw[idx]
        else:
            k = self.o_k[idx]
            u = k[:, 0:1] * Xc[..., 0] / z + k[:, 2:3]
            v = k[:, 1:2] * Xc[..., 1] / z + k[:, 3:4]
            tgt = self.o_pix[idx]
        out = np.zeros((len(idx), 4, 3))
        sg = self.o_sig[idx]
        out[..., 0] = (u - tgt[..., 0]) / sg
        out[..., 1] = (v - tgt[..., 1]) / sg
        d = self.o_dep[idx]
        if self.reg_idx >= 0:  # the depth sample point is (dx, dy) px from the colour pixel
            g = self.o_grad[idx]
            d = np.where(
                d > 0, d + g[..., 0] * p[self.reg_idx] + g[..., 1] * p[self.reg_idx + 1], d
            )
        dm = p[self.s_idx] * d + p[self.b_idx] if self.s_idx >= 0 else d
        out[..., 2] = np.where(d > 0, (Xc[..., 2] - dm) / depth_sigma(d), 0.0)
        return out.reshape(len(idx), 12)

    def jacobian(self, p, r0):
        J = np.zeros((self.n_obs * 12, self.npar))
        for j in range(self.npar):
            idx = self.aff[j]
            if len(idx) == 0:
                continue
            q = p.copy()
            eps = 1e-6
            q[j] += eps
            d = (self.resid(q, idx) - r0[idx]) / eps
            rows = (idx[:, None] * 12 + np.arange(12)).ravel()
            J[rows, j] = d.ravel()
        return J

    def prior(self, p):
        """Roll prior: (diagonal weight vector, gradient) over the parameters."""
        w = np.zeros(self.npar)
        sig = math.radians(ROLL_SIGMA_DEG)
        for k in np.flatnonzero(self.roll_prior):
            w[self.phi_idx[k]] = 1.0 / sig**2
        if self.s_idx >= 0:  # weak: the data fix the depth bias, this only stops a runaway
            w[self.s_idx] = 1.0 / DEPTH_SCALE_PRIOR**2
            w[self.b_idx] = 1.0 / DEPTH_OFFSET_PRIOR_M**2
        for idx, sig, *_ in [(r[0], r[2]) for r in self.soft_rows] + self.extra_prior:
            w[idx] = 1.0 / sig**2
        return w, w * (p - self.pc)

    def corner_prior(self, p):
        """Measured corner angles as Gauss-Newton terms: (H (npar, npar), gradient, cost)."""
        H, g, cost = np.zeros((self.npar, self.npar)), np.zeros(self.npar), 0.0
        for deg, sd, terms in self.corner_rows:
            j = np.zeros(self.npar)
            ang = 90.0
            for idx, s in terms:
                ang += s * math.degrees(math.atan(p[idx]))
                j[idx] += s * math.degrees(1.0) / (1.0 + p[idx] ** 2)
            r = (ang - deg) / sd
            j /= sd
            H += np.outer(j, j)
            g += j * r
            cost += 0.5 * r * r
        return H, g, cost

    def cost(self, p, r):
        w, _ = self.prior(p)
        return _rho(r) + 0.5 * float(np.sum(w * (p - self.pc) ** 2)) + self.corner_prior(p)[2]


def _rotvec(R: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.Rodrigues(R)[0].reshape(3)


def _huber_weights(r: np.ndarray) -> np.ndarray:
    """Square roots of IRLS weights, shaped like ``r`` (n, 12)."""
    rr = r.reshape(-1, 4, 3)
    rn = np.hypot(rr[..., 0], rr[..., 1])
    wr = np.where(rn <= HUBER, 1.0, np.sqrt(HUBER / np.maximum(rn, 1e-12)))
    ad = np.abs(rr[..., 2])
    wd = np.where(ad <= HUBER, 1.0, np.sqrt(HUBER / np.maximum(ad, 1e-12)))
    return np.stack([wr, wr, wd], axis=-1).reshape(r.shape)


def _rho(r: np.ndarray) -> float:
    rr = r.reshape(-1, 4, 3)
    rn = np.hypot(rr[..., 0], rr[..., 1])
    ad = np.abs(rr[..., 2])

    def h(x):
        return np.where(x <= HUBER, 0.5 * x * x, HUBER * (x - 0.5 * HUBER))

    return float(h(rn).sum() + h(ad).sum())


# --- solver ---------------------------------------------------------------------------


REG_PRIOR_PX = 3.0  # 1-sigma of the prior on the depth-to-colour registration shift, px
INTR_F_PRIOR_FRAC = 0.01  # prior on fx, fy: this fraction of the ChArUco value (unverified)
INTR_C_PRIOR_PX = 3.0  # prior on cx, cy around the ChArUco fit, px (unverified)
INTR_K_PRIOR = 0.05  # prior on k1, k2 around the ChArUco fit (unverified)
CHI2_99 = {8: 20.09, 9: 21.67, 10: 23.21, 11: 24.72, 12: 26.22}  # 99% point by dof (8 + depth)


def solve_survey(
    spec: SurveySpec,
    cameras: dict[str, Camera],
    frames: list[Frame],
    *,
    outlier_rounds: int = 0,
    **kw,
) -> SurveyResult:
    """Solve the markers named in ``spec`` from ``frames``; see ``_solve_once`` for ``kw``.

    With ``outlier_rounds`` > 0, after each solve an observation (one marker in one keyframe)
    whose normalised residual chi2 exceeds the 99% point is dropped and the survey is solved
    again, at most that many times. The residuals are first scaled by the median observation's
    chi2 per dof when that is above 1 (the sigmas are optimistic), so a systematically
    underestimated sigma does not delete everything. Dropped counts are in ``dropped_obs``.
    """
    res = _solve_once(spec, cameras, frames, **kw)
    dropped: dict[int, int] = {}
    cur = list(frames)
    for _ in range(outlier_rounds):
        if not res.obs_chi2:
            break
        scale = max(1.0, float(np.median([c / d for _, _, c, d in res.obs_chi2])) / 0.92)
        bad = [(f, i) for f, i, c, d in res.obs_chi2 if c > CHI2_99[d] * scale]
        if not bad:
            break
        for f, i in bad:
            dropped[i] = dropped.get(i, 0) + 1
            fr = cur[f]
            cur[f] = replace(
                fr,
                corners={k: v for k, v in fr.corners.items() if k != i},
                depth={k: v for k, v in (fr.depth or {}).items() if k != i} or None,
                depth_info={k: v for k, v in (fr.depth_info or {}).items() if k != i} or None,
                sigma_px={k: v for k, v in (fr.sigma_px or {}).items() if k != i} or None,
            )
        try:
            res = _solve_once(spec, cameras, cur, **kw)
        except ValueError:  # nothing left to solve: keep the previous solution
            break
    res.dropped_obs = dropped
    res.weak = sorted(i for i, n in res.n_keyframes.items() if n == 1)
    return res


def _solve_once(
    spec: SurveySpec,
    cameras: dict[str, Camera],
    frames: list[Frame],
    *,
    px_sigma: float = PX_SIGMA,
    max_iter: int = 60,
    use_depth: bool = True,
    depth_bias: bool = False,
    soft: bool = False,
    register: bool = False,
    refine_intrinsics: bool = False,
) -> SurveyResult:
    """Solve the markers named in ``spec`` from ``frames``. See the module doc.

    ``register`` adds a depth-to-colour registration shift (dx, dy) in pixels: a corner's depth
    is read at the plane's depth shifted by gradient * (dx, dy). It is observable only from
    markers seen obliquely (the plane's depth gradient is then nonzero) and has a 3 px prior.
    ``refine_intrinsics`` solves (fx, fy, cx, cy, k1, k2) of every camera, with priors around
    the ChArUco fit, against the raw corner pixels; k3 and the tangential terms stay fixed.

    ``soft`` turns every given coordinate (a wall, floor or ceiling plane) and every shared-value
    tie into a Gaussian prior with the marker's ``sigma_m`` or ``spec.soft_sigma_m`` (5 mm),
    so a taped marker that is really 3 mm off its plane is not forced onto it; the residuals
    are in ``SurveyResult.constraints``. Off by default like ``depth_bias`` (the frozen tests
    assume hard constraints); the tools switch it on.

    ``depth_bias`` adds two unknowns, a scale s and an offset b, so that a measured depth d
    counts as s * d + b (registered Kinect depth is not guaranteed unbiased). Off by default:
    on unbiased synthetic depth it cost up to 0.9 cm of position accuracy (seed 6 of
    ``test_depth_helps``: 1.3 cm without, 2.4 cm with), so the survey tools ask for it and
    report s and b with their sigmas, which is the evidence for keeping it.
    """
    pix_u: list[dict[int, np.ndarray]] = []
    depth: list[dict[int, np.ndarray] | None] = []
    for fr in frames:
        cam = cameras[fr.camera]
        pix_u.append({i: _undistort(cam, c) for i, c in fr.corners.items() if i in spec.markers})
        depth.append(fr.depth if (use_depth and fr.depth) else None)
    init = _initial_guess(spec, cameras, frames, pix_u)
    if not init[0]:
        raise ValueError("survey: no frame sees a marker whose orientation is known")
    has_depth = any(
        any(np.any(v > 0) for v in d.values()) for d in depth if d
    )  # at least one positive depth reading
    bias = depth_bias and has_depth
    prob = _Problem(
        spec,
        cameras,
        frames,
        pix_u,
        depth,
        init,
        px_sigma,
        bias,
        soft,
        register and has_depth,
        refine_intrinsics,
    )
    p = prob.p0.copy()
    all_idx = np.arange(prob.n_obs)
    r = prob.resid(p, all_idx)
    cost, lam, it = prob.cost(p, r), 1e-3, 0
    for _ in range(max_iter):
        it += 1
        J = prob.jacobian(p, r)
        sw = _huber_weights(r).ravel()
        Jw, rw = J * sw[:, None], r.ravel() * sw
        pw, pg = prob.prior(p)
        cH, cg, _ = prob.corner_prior(p)
        A = Jw.T @ Jw + np.diag(pw) + cH
        g = Jw.T @ rw + pg + cg
        diag = np.maximum(np.diag(A), 1e-9)
        improved = False
        for _ in range(12):
            try:
                dx = np.linalg.solve(A + lam * np.diag(diag), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            q = p + dx
            rq = prob.resid(q, all_idx)
            cq = prob.cost(q, rq)
            if cq < cost:
                rel = (cost - cq) / max(cost, 1e-12)
                p, r, cost, lam, improved = q, rq, cq, max(lam / 3, 1e-9), True
                break
            lam *= 4
        if not improved or np.linalg.norm(dx) < 1e-9 or rel < 1e-10:
            break
    return _result(spec, frames, prob, p, r, init, it)


def _result(spec, frames, prob, p, r, init, iters) -> SurveyResult:
    F = prob.F
    J = prob.jacobian(p, r)
    sw = _huber_weights(r).ravel()
    Jw = J * sw[:, None]
    pw, _ = prob.prior(p)
    A = Jw.T @ Jw + np.diag(pw) + prob.corner_prior(p)[0]
    # a tiny ridge: a direction the data cannot fix (a marker group tied to the rest by no
    # known z, say) then shows as an enormous sigma, not as a confident zero
    cov = np.linalg.inv(A + 1e-9 * np.eye(prob.npar))
    nres = int(np.count_nonzero(prob.o_dep > 0)) + 8 * prob.n_obs
    chi2 = float(np.sum((r.ravel() * sw) ** 2))
    vfac = max(1.0, chi2 / max(nres - prob.npar, 1))
    cov *= vfac
    rr0 = r.reshape(-1, 4, 3)
    dof_o = 8 + np.count_nonzero(prob.o_dep > 0, axis=1)
    chi2_o = (rr0[..., :2] ** 2).sum(axis=(1, 2)) + (rr0[..., 2] ** 2).sum(axis=1)
    obs_chi2 = [
        (prob.fids[prob.o_f[k]], prob.mids[prob.o_m[k]], float(chi2_o[k]), int(dof_o[k]))
        for k in range(prob.n_obs)
    ]
    n_kf = {i: int(np.sum(prob.o_m == k)) for k, i in enumerate(prob.mids)}
    cen = prob.centres(p)
    shared = {n: float(p[6 * F + k]) for k, n in enumerate(prob.snames)}
    shared_sigma = {
        n: float(math.sqrt(max(cov[6 * F + k, 6 * F + k], 0.0))) for k, n in enumerate(prob.snames)
    }
    markers, rms, sigma, cov_xy = {}, {}, {}, {}
    rr = r.reshape(-1, 4, 3)
    px_err = np.hypot(rr[..., 0], rr[..., 1]) * prob.o_sig  # px, per corner
    turn = np.degrees(prob.wall_turn(p))
    lines = list(prob.line_param.values())
    for k, i in enumerate(prob.mids):
        ms = spec.markers[i]
        phi = float(p[prob.phi_idx[k]])
        if ms.kind == "wall":
            mk = Marker(
                i,
                tuple(map(float, cen[k])),
                "wall",
                (ms.yaw_deg + float(turn[k])) % 360.0,
                math.degrees(phi),
                ms.size_m,
            )
        else:
            yaw = phi if ms.kind == "floor" else -phi
            mk = Marker(
                i, tuple(map(float, cen[k])), ms.kind, math.degrees(yaw) % 360.0, 0.0, ms.size_m
            )
        markers[i] = mk
        sel = prob.o_m == k
        rms[i] = float(np.sqrt(np.mean(px_err[sel] ** 2)))
        Mc = np.zeros((3, prob.npar))  # d centre / d parameters (wall slopes make it non-unit)
        touch = {int(j) for j in (*prob.c_free[k], *prob.c_sidx[k]) if j >= 0} | set(lines)
        for j in touch:
            q = p.copy()
            q[j] += 1e-6
            Mc[:, j] = (prob.centres(q)[k] - cen[k]) / 1e-6
        C = Mc @ cov @ Mc.T
        sigma[i] = tuple(float(math.sqrt(max(C[a, a], 0.0))) for a in range(3))
        cov_xy[i] = C[:2, :2]
    dep = r.reshape(-1, 4, 3)[..., 2]
    have = prob.o_dep > 0
    dep_m = dep[have] * depth_sigma(prob.o_dep[have])  # residual in metres
    depth_rms = float(np.sqrt(np.mean(dep_m**2))) if have.any() else 0.0
    bins = _depth_bins(prob.o_dep[have], dep_m)
    biased = prob.s_idx >= 0
    scale = float(p[prob.s_idx]) if biased else 1.0
    offset = float(p[prob.b_idx]) if biased else 0.0
    checks = _check_rows(spec, prob, p, cov)
    rulers = _ruler_rows(spec, prob, p, cov)
    poses: list = [None] * len(frames)
    Rs = _rodrigues(p[: 6 * F].reshape(-1, 6)[:, :3])
    for k, f in enumerate(prob.fids):
        poses[f] = (Rs[k], p[6 * k + 3 : 6 * k + 6].copy())
    return SurveyResult(
        markers=markers,
        shared=shared,
        shared_sigma=shared_sigma,
        rms_px=rms,
        sigma_m=sigma,
        cov_xy=cov_xy,
        unseen=sorted(i for i in spec.markers if i not in markers),
        frame_poses=poses,
        rms_all_px=float(np.sqrt(np.mean(px_err**2))) if px_err.size else 0.0,
        depth_rms_m=depth_rms,
        iterations=iters,
        dropped_frames=[f for f in range(len(frames)) if poses[f] is None],
        depth_scale=scale,
        depth_offset_m=offset,
        depth_scale_sigma=float(math.sqrt(max(cov[prob.s_idx, prob.s_idx], 0.0)))
        if biased
        else None,
        depth_offset_sigma=float(math.sqrt(max(cov[prob.b_idx, prob.b_idx], 0.0)))
        if biased
        else None,
        depth_bins=bins,
        depth_sigma_fit=_sigma_curve(bins),
        checks=checks,
        rulers=rulers,
        obs_chi2=obs_chi2,
        n_keyframes=n_kf,
        variance_factor=vfac,
        registration_px=(float(p[prob.reg_idx]), float(p[prob.reg_idx + 1]))
        if prob.reg_idx >= 0
        else None,
        registration_sigma_px=(
            float(math.sqrt(max(cov[prob.reg_idx, prob.reg_idx], 0.0))),
            float(math.sqrt(max(cov[prob.reg_idx + 1, prob.reg_idx + 1], 0.0))),
        )
        if prob.reg_idx >= 0
        else None,
        intrinsics={
            name: {
                key: (float(p[j0 + j]), float(math.sqrt(max(cov[j0 + j, j0 + j], 0.0))))
                for j, key in enumerate(("fx", "fy", "cx", "cy", "k1", "k2"))
            }
            for name, j0 in prob.intr_idx.items()
        },
        walls={
            _line_name(key): (
                math.degrees(math.atan(p[j])),
                math.degrees(math.sqrt(max(cov[j, j], 0.0)) / (1.0 + p[j] ** 2)),
            )
            for key, j in prob.line_param.items()
        },
        constraints=[
            ConstraintRow(
                i,
                "xyz"[a],
                "shared" if spec.markers[i].coords[a].shared else "fixed",
                float(p[idx] - prob.pc[idx]),
                sig,
            )
            for idx, _, sig, i, a in prob.soft_rows
        ],
    )


def _depth_bins(d: np.ndarray, res_m: np.ndarray) -> list[DepthBin]:
    """Residuals (m) of depth readings at distances ``d`` (m), grouped by DEPTH_BIN_EDGES_M."""
    edges = (0.0, *DEPTH_BIN_EDGES_M, math.inf)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        sel = (d >= lo) & (d < hi)
        if not sel.any():
            out.append(DepthBin(lo, hi, 0, 0.0, 0.0, 0.0, 0.0))
            continue
        out.append(
            DepthBin(
                lo,
                hi,
                int(sel.sum()),
                float(d[sel].mean()),
                float(res_m[sel].mean() * 1000.0),
                float(np.sqrt(np.mean(res_m[sel] ** 2)) * 1000.0),
                float(depth_sigma(float(d[sel].mean())) * 1000.0),
            )
        )
    return out


def _sigma_curve(bins: list[DepthBin]) -> tuple[float, float] | None:
    """Least-squares fit of rms = a + b d^2 (metres) to the bins with enough readings.

    Each bin enters at its mean distance squared. The residual includes solver error and the
    registration offset, so this is an upper bound
    on the sensor noise, not the noise itself.
    """
    use = [b for b in bins if b.count >= MIN_BIN_FOR_FIT]
    if len(use) < 2:
        return None
    d2 = np.array([b.mean_d_m**2 for b in use])
    y = np.array([b.rms_mm / 1000.0 for b in use])
    A = np.column_stack([np.ones_like(d2), d2])
    a, b = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(a), float(b)


def _check_rows(spec, prob, p, cov) -> list[CheckRow]:
    rows = []
    cen = prob.centres(p)
    for k, i in enumerate(prob.mids):
        for a, c in enumerate(spec.markers[i].coords):
            if not c.check:
                continue
            v = np.zeros(prob.npar)
            v[prob.c_free[k, a]] = 1.0
            given = c.value
            if c.shared is not None:
                j = 6 * prob.F + prob.snames.index(c.shared)
                v[j] -= 1.0
                given += p[j]
            j = prob.line_param.get((a, c.shared))
            if j is not None and a < 2:  # a distance from a skewed wall: the line at this point
                given += p[j] * cen[k, 1 - a]
                v[j] -= cen[k, 1 - a]
            rows.append(
                CheckRow(i, "xyz"[a], float(cen[k, a]), float(given), float(np.sqrt(v @ cov @ v)))
            )
    return rows


def _ruler_rows(spec, prob, p, cov) -> list[RulerRow]:
    rows = []
    pos = {i: k for k, i in enumerate(prob.mids)}

    def point(q, i, pt):
        k = np.array([pos[i]])
        if pt == "c":
            return prob.centres(q)[k][0]
        return prob.corners_world(q, k)[0, pt]

    def length(q, r):
        return float(np.linalg.norm(point(q, r.a, r.a_pt) - point(q, r.b, r.b_pt)))

    for r in spec.rulers:
        label = r.name or f"id {r.a} pt {r.a_pt} to id {r.b} pt {r.b_pt}"
        if r.a not in pos or r.b not in pos:
            rows.append(RulerRow(label, math.nan, math.nan, r.length_m, r.sigma_m, "not solved"))
            continue
        L0 = length(p, r)
        g = np.zeros(prob.npar)
        for j in range(6 * prob.F, prob.npar):  # frame poses do not move a marker
            q = p.copy()
            q[j] += 1e-6
            g[j] = (length(q, r) - L0) / 1e-6
        note = "own side: tests size_m, an input, not the solution" if r.a == r.b else ""
        rows.append(
            RulerRow(label, L0, float(np.sqrt(max(g @ cov @ g, 0.0))), r.length_m, r.sigma_m, note)
        )
    return rows


# --- output ---------------------------------------------------------------------------


def _line_name(key: tuple[int, str | None]) -> str:
    """("y=0", "x=MAX_X", ...) for a wall line key (axis, shared name)."""
    return f"{'xy'[key[0]]}={key[1] or 0}"


def _corner_angles(walls: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Interior angles of the room's four corners from the fitted wall turns, degrees.

    Empty unless all three of y=0, x=MAX_X and y=MAX_Y were fitted.
    """
    if not all(n in walls for n in ("y=0", "x=MAX_X", "y=MAX_Y")):
        return {}
    return {c: 90.0 + sum(s * walls[n][0] for n, s in terms) for c, terms in _CORNER_LINES.items()}


def format_report(result: SurveyResult) -> list[str]:
    """Plain text lines: shared values, then one line per marker with residual and sigma."""
    lines = [
        f"rms {result.rms_all_px:.2f} px over all corners, {result.iterations} iterations"
        + (f", depth rms {result.depth_rms_m * 100:.1f} cm" if result.depth_rms_m else "")
    ]
    for n, v in result.shared.items():
        flag = "  UNDETERMINED" if result.shared_sigma[n] > 0.5 else ""
        lines.append(
            f"  {n} = {v:.3f} m (+-{min(result.shared_sigma[n], 99.0) * 100:.1f} cm){flag}"
        )
    for n, (deg, sd) in result.walls.items():
        lines.append(f"  wall {n}: {deg:+.2f} deg off square (+-{sd:.2f}), x=0 the reference")
    corners = _corner_angles(result.walls)
    if corners:
        lines.append(
            "  corner angles: " + ", ".join(f"{c} {a:.1f}" for c, a in corners.items()) + " deg"
        )
    for i, m in sorted(result.markers.items()):
        s = result.sigma_m[i]
        lines.append(
            f"  id {i:2d} {m.kind:7s} ({m.center[0]:.3f}, {m.center[1]:.3f}, {m.center[2]:.3f}) m"
            f"  yaw {m.yaw_deg:6.1f} roll {m.roll_deg:5.1f}  rms {result.rms_px[i]:.2f} px"
            f"  +-({s[0] * 100:.1f}, {s[1] * 100:.1f}, {s[2] * 100:.1f}) cm"
        )
    loose = sorted(i for i, s in result.sigma_m.items() if max(s) > 0.5)
    if loose:
        lines.append(
            f"  UNDETERMINED (sigma over 0.5 m): ids {loose}; no frame ties them to a marker with "
            "a known x, y or z. Film a view that shows them together with the others."
        )
    if result.unseen:
        lines.append(f"  never seen: {result.unseen}")
    if result.dropped_frames:
        lines.append(f"  frames that could not be placed: {result.dropped_frames}")
    if result.dropped_obs:
        lines.append(
            "  outliers dropped (chi2 over the 99% point): "
            + ", ".join(f"id {i}: {n}" for i, n in sorted(result.dropped_obs.items()))
        )
    if result.weak:
        lines.append(
            f"  WEAK (seen in one keyframe only, no redundancy): ids {result.weak}; "
            "film them from a second place"
        )
    if result.variance_factor > 1.0:
        lines.append(
            f"  sigmas scaled by sqrt({result.variance_factor:.2f}): the residuals are larger "
            "than the assumed noise"
        )
    if result.constraints:
        worst = sorted(result.constraints, key=lambda c: -abs(c.residual_m) / c.sigma_m)
        far = sum(abs(c.residual_m) > 2 * c.sigma_m for c in worst)
        lines.append(
            f"  soft constraints: {len(worst)} priors, {far} moved over 2 sigma; "
            "largest residuals (mm, solved - given):"
        )
        for c in worst[:6]:
            lines.append(
                f"    id {c.marker:2d} {c.axis} {c.kind:6s} {c.residual_m * 1000:+6.1f} "
                f"(sigma {c.sigma_m * 1000:.0f})"
            )
    if result.registration_px is not None:
        sg = result.registration_sigma_px or (0.0, 0.0)
        lines.append(
            f"  depth registration shift: dx {result.registration_px[0]:+.2f} (+-{sg[0]:.2f}) "
            f"dy {result.registration_px[1]:+.2f} (+-{sg[1]:.2f}) px; a shift within its sigma "
            "is not evidence of a shift"
        )
    for name, vals in result.intrinsics.items():
        lines.append(
            f"  refined intrinsics {name}: "
            + " ".join(f"{k} {v:.4g} (+-{s:.2g})" for k, (v, s) in vals.items())
        )
    lines += format_coverage(coverage(result))
    lines += _depth_lines(result) + _check_lines(result)
    return lines


COVER_SIGMA_M = 0.02  # a marker with a 3-D sigma above this wants more views
COVER_SPREAD_DEG = 20.0  # ... or a spread of viewing directions below this


@dataclass(frozen=True)
class CoverageRow:
    """How well one marker has been seen so far."""

    marker: int
    keyframes: int
    spread_deg: float  # largest angle between two viewing directions (marker to camera)
    sigma_m: float  # 3-D 1-sigma of the centre
    needs_more: bool


def coverage(result: SurveyResult) -> list[CoverageRow]:
    """Per marker: keyframes, angular spread of the views, sigma; flags what needs more views.

    Viewing directions come from the solved camera poses and the marker centre, so a marker
    filmed ten times from one spot has ten keyframes and a spread of zero.
    """
    dirs: dict[int, list[np.ndarray]] = {}
    for f, i, _, _ in result.obs_chi2:
        pose = result.frame_poses[f]
        if pose is None or i not in result.markers:
            continue
        v = -pose[0].T @ pose[1] - np.array(result.markers[i].center)
        n = np.linalg.norm(v)
        if n > 1e-9:
            dirs.setdefault(i, []).append(v / n)
    rows = []
    for i in sorted(result.markers):
        d = dirs.get(i, [])
        spread = 0.0
        for a in range(len(d)):
            for b in range(a + 1, len(d)):
                spread = max(spread, math.degrees(math.acos(min(1.0, max(-1.0, d[a] @ d[b])))))
        sg = float(np.linalg.norm(result.sigma_m[i]))
        rows.append(
            CoverageRow(
                i,
                result.n_keyframes.get(i, len(d)),
                spread,
                sg,
                sg > COVER_SIGMA_M or spread < COVER_SPREAD_DEG,
            )
        )
    return rows


def format_coverage(rows: list[CoverageRow], *, full: bool = True) -> list[str]:
    """Coverage table (``full``) and the line naming the markers that need more views."""
    lines = []
    if full:
        lines.append("  coverage: id  keyframes  view spread  sigma")
        for r in rows:
            lines.append(
                f"    {r.marker:2d}  {r.keyframes:5d}  {r.spread_deg:8.0f} deg  "
                f"{r.sigma_m * 100:6.1f} cm{'   needs more views' if r.needs_more else ''}"
            )
    need = [r.marker for r in rows if r.needs_more]
    lines.append(
        f"  need more views (sigma over {COVER_SIGMA_M * 100:.0f} cm or spread under "
        f"{COVER_SPREAD_DEG:.0f} deg): {need if need else 'none'}"
    )
    return lines


def _depth_lines(result: SurveyResult) -> list[str]:
    lines = []
    if result.depth_scale_sigma is not None:
        lines.append(
            f"  depth bias: corrected = {result.depth_scale:.4f} (+-{result.depth_scale_sigma:.4f})"
            f" * measured {result.depth_offset_m * 1000:+.1f} (+-"
            f"{(result.depth_offset_sigma or 0.0) * 1000:.1f}) mm"
        )
    if any(b.count for b in result.depth_bins):
        lines.append("  depth residuals by distance, predicted - corrected measured (mm):")
        lines.append("    bin (m)        n    mean    rms   assumed sigma")
        for b in result.depth_bins:
            hi = "inf" if math.isinf(b.hi_m) else f"{b.hi_m:.1f}"
            if b.count:
                lines.append(
                    f"    {b.lo_m:.1f}-{hi:>3s}  {b.count:6d}  {b.mean_mm:6.1f} {b.rms_mm:6.1f}"
                    f"   {b.assumed_mm:6.1f}"
                )
            else:
                lines.append(f"    {b.lo_m:.1f}-{hi:>3s}       0")
    if result.depth_sigma_fit is not None:
        a, b = result.depth_sigma_fit
        lines.append(
            f"  fitted depth sigma: {a * 1000:.1f} mm + {b * 1000:.2f} mm/m^2 * d^2 "
            "(assumed 10.0 + 3.00); an upper bound on sensor noise: it includes solver error"
        )
    return lines


def _check_lines(result: SurveyResult) -> list[str]:
    lines = []
    for c in result.checks:
        lines.append(
            f"  check id {c.marker} {c.axis}: solved {c.solved:.3f} m, given {c.given:.3f} m, "
            f"diff {c.diff * 1000:+.0f} mm over sigma {c.sigma * 1000:.0f} mm = "
            f"{c.diff / max(c.sigma, 1e-9):+.1f} sigma"
        )
    for r in result.rulers:
        if math.isnan(r.predicted_m):
            lines.append(f"  ruler {r.label}: {r.note}")
            continue
        lines.append(
            f"  ruler {r.label}: predicted {r.predicted_m * 1000:.1f} "
            f"(+-{r.sigma_m * 1000:.1f}) mm,"
            f" measured {r.measured_m * 1000:.1f} (+-{r.measured_sigma_m * 1000:.1f}) mm, diff "
            f"{r.diff * 1000:+.1f} mm = {r.sigmas:+.1f} sigma" + (f"  [{r.note}]" if r.note else "")
        )
    return lines


# --- cross-validation -----------------------------------------------------------------


@dataclass
class CVResult:
    """K-fold cross-validation of the survey: error on frames held out of the solve."""

    k: int
    heldout_rms_px: float  # over the corners of held-out frames, pose fitted to the solved markers
    heldout_corners: int
    heldout_depth_rms_m: float | None  # held-out corner depth against the prediction, or None
    heldout_depth_n: int
    spread_m: dict[int, float]  # per marker: RMS distance of the folds' centres from their mean
    jackknife_m: dict[int, float]  # per marker: jackknife 1-sigma, sqrt((K-1)/K * sum of d^2)
    failed_folds: list[int]
    frames_skipped: int  # held-out frames with fewer than two solved markers


def cross_validate(
    spec: SurveySpec,
    cameras: dict[str, Camera],
    frames: list[Frame],
    k: int,
    *,
    seed: int = 0,
    **solve_kw,
) -> CVResult:
    """K-fold cross-validation over keyframes.

    Frames are dealt into ``k`` folds at random (``seed``). For each fold the survey is solved
    on the other folds; each held-out frame's camera pose is then fitted by PnP to the solved
    markers it shows (two or more) and the corners are reprojected: the RMS pixel error is
    what the solution predicts for a view it has not seen (the pose fit uses the frame's own
    corners, so this tests the marker layout, not the pose). Where the frame has depth, the
    predicted depth at those corners is compared with the (bias-corrected) reading, an
    independent check. The spread of each marker's centre across the folds is a resampling
    estimate of how much one frame more or less moves it.
    """
    import cv2

    if k < 2 or k > len(frames):
        raise ValueError(f"cross-validation needs 2 <= K <= {len(frames)} frames, got {k}")
    order = np.random.default_rng(seed).permutation(len(frames))
    sq_px: list[float] = []
    dres: list[float] = []
    centres: dict[int, list[np.ndarray]] = {}
    failed, skipped = [], 0
    for fold in range(k):
        held = sorted(order[fold::k].tolist())
        train = [fr for n, fr in enumerate(frames) if n not in held]
        try:
            res = solve_survey(spec, cameras, train, **solve_kw)
        except (ValueError, np.linalg.LinAlgError):
            failed.append(fold)
            continue
        for i, m in res.markers.items():
            centres.setdefault(i, []).append(np.array(m.center))
        from ledroom.camcal import marker_corners_world

        for n in held:
            fr = frames[n]
            ids = sorted(i for i in fr.corners if i in res.markers)
            if len(ids) < 2:
                skipped += 1
                continue
            cam = cameras[fr.camera]
            world = np.concatenate([marker_corners_world(res.markers[i], spec.size_m) for i in ids])
            pix = np.concatenate([_undistort(cam, fr.corners[i]) for i in ids])
            ok, rvec, tvec = cv2.solvePnP(world, pix, cam.K, None, flags=cv2.SOLVEPNP_SQPNP)
            if not ok:
                skipped += 1
                continue
            rvec, tvec = cv2.solvePnPRefineLM(world, pix, cam.K, None, rvec, tvec)
            proj = cv2.projectPoints(world, rvec, tvec, cam.K, None)[0].reshape(-1, 2)
            sq_px += np.sum((proj - pix) ** 2, axis=1).tolist()
            if fr.depth:
                R = cv2.Rodrigues(rvec)[0]
                zc = (world @ R.T + tvec.reshape(3))[:, 2]
                meas = np.concatenate([fr.depth.get(i, np.zeros(4)) for i in ids])
                have = meas > 0
                dres += (zc[have] - (res.depth_scale * meas[have] + res.depth_offset_m)).tolist()
    spread, jack = {}, {}
    for i, cs in centres.items():
        if len(cs) < 2:
            continue
        dev = np.array(cs) - np.mean(cs, axis=0)
        spread[i] = float(np.sqrt(np.mean(np.sum(dev**2, axis=1))))
        jack[i] = float(np.sqrt((k - 1) / k * np.sum(dev**2)))
    return CVResult(
        k,
        float(np.sqrt(np.mean(sq_px))) if sq_px else math.nan,
        len(sq_px),
        float(np.sqrt(np.mean(np.square(dres)))) if dres else None,
        len(dres),
        spread,
        jack,
        failed,
        skipped,
    )


CLUSTER_M = 0.3  # keyframes of one camera within this distance count as one camera position


@dataclass
class BootstrapResult:
    """Cluster bootstrap of the survey: how much marker centres move when whole camera
    positions are resampled."""

    n_requested: int
    n_ok: int  # replicates that solved
    clusters: int  # camera-position clusters in the data
    lo: dict[int, tuple[float, float, float]]  # 2.5th percentile of the centre, per axis
    hi: dict[int, tuple[float, float, float]]  # 97.5th percentile
    half_m: dict[int, tuple[float, float, float]]  # (hi - lo) / 2, per axis: the 95% interval


def camera_clusters(frames: list[Frame], poses, radius_m: float = CLUSTER_M) -> list[list[int]]:
    """Group frame indices by camera and position: keyframes from one spot share errors
    (lens, depth bias, the person's wobble), so they are not independent samples.

    ``poses`` is ``SurveyResult.frame_poses``; a frame without one is a cluster of its own.
    """
    groups: list[tuple[str, np.ndarray | None, list[int]]] = []
    for k, fr in enumerate(frames):
        pos = None if poses[k] is None else -poses[k][0].T @ poses[k][1]
        for name, centre, members in groups:
            if (
                name == fr.camera
                and pos is not None
                and centre is not None
                and np.linalg.norm(pos - centre) < radius_m
            ):
                members.append(k)
                break
        else:
            groups.append((fr.camera, pos, [k]))
    return [g[2] for g in groups]


def bootstrap_survey(
    spec: SurveySpec,
    cameras: dict[str, Camera],
    frames: list[Frame],
    n: int,
    *,
    seed: int = 0,
    base: SurveyResult | None = None,
    **solve_kw,
) -> BootstrapResult | None:
    """Resample whole camera-position clusters with replacement ``n`` times and solve each.

    The 95% interval of each marker centre is the 2.5 to 97.5 percentile of the replicates in
    which it was seen. Outlier gating is not repeated in the replicates (cost); pass the
    frames you want gated already. Returns None when the data has fewer than 2 clusters.
    """
    base = base or solve_survey(spec, cameras, frames, **solve_kw)
    groups = camera_clusters(frames, base.frame_poses)
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(seed)
    cen: dict[int, list[tuple[float, float, float]]] = {}
    ok = 0
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        sample = [frames[k] for g in pick for k in groups[g]]
        try:
            res = _solve_once(spec, cameras, sample, **solve_kw)
        except ValueError:
            continue
        ok += 1
        for i, m in res.markers.items():
            cen.setdefault(i, []).append(m.center)
    lo, hi, half = {}, {}, {}
    for i, c in cen.items():
        if len(c) < max(3, ok // 4):  # seen in too few replicates for an interval
            continue
        a = np.percentile(np.array(c), [2.5, 97.5], axis=0)
        lo[i], hi[i] = tuple(map(float, a[0])), tuple(map(float, a[1]))
        half[i] = tuple(float(x) for x in (a[1] - a[0]) / 2)
    return BootstrapResult(n, ok, len(groups), lo, hi, half)


def format_bootstrap(b: BootstrapResult | None) -> list[str]:
    """Report lines for ``bootstrap_survey``."""
    if b is None:
        return ["  bootstrap: needs at least two camera positions"]
    lines = [
        f"  bootstrap over {b.clusters} camera positions, {b.n_ok}/{b.n_requested} replicates "
        "solved; 95% interval (cm):"
    ]
    for i, h in sorted(b.half_m.items()):
        lines.append(f"    id {i:2d}  +-({h[0] * 100:.1f}, {h[1] * 100:.1f}, {h[2] * 100:.1f})")
    return lines


def format_cv(cv: CVResult) -> list[str]:
    """Report lines for a cross-validation result."""
    lines = [
        f"cross-validation, {cv.k} folds: held-out reprojection rms {cv.heldout_rms_px:.2f} px "
        f"over {cv.heldout_corners} corners"
        + (
            f", held-out depth rms {cv.heldout_depth_rms_m * 1000:.0f} mm over "
            f"{cv.heldout_depth_n} corners"
            if cv.heldout_depth_rms_m is not None
            else ""
        )
    ]
    if cv.spread_m:
        lines.append("  marker position across folds, cm (rms spread / jackknife sigma):")
        for i in sorted(cv.spread_m):
            lines.append(
                f"    id {i:2d}  {cv.spread_m[i] * 100:5.1f} / {cv.jackknife_m[i] * 100:5.1f}"
            )
        rms = math.sqrt(np.mean([v**2 for v in cv.spread_m.values()]))
        lines.append(
            f"  all markers: rms spread {rms * 100:.1f} cm, "
            f"worst {max(cv.spread_m.values()) * 100:.1f}"
        )
    if cv.failed_folds:
        lines.append(f"  folds that could not be solved: {cv.failed_folds}")
    if cv.frames_skipped:
        lines.append(f"  held-out frames with fewer than 2 solved markers: {cv.frames_skipped}")
    return lines


# --- repeatability --------------------------------------------------------------------


def compare_markers(
    a: dict[int, Marker], b: dict[int, Marker]
) -> tuple[dict[int, np.ndarray], list[int], list[int]]:
    """Centre difference b - a (m) per id in both, then the ids only in a, only in b."""
    both = sorted(set(a) & set(b))
    diffs = {i: np.array(b[i].center) - np.array(a[i].center) for i in both}
    return diffs, sorted(set(a) - set(b)), sorted(set(b) - set(a))


def format_comparison(diffs, only_a, only_b) -> list[str]:
    """Report lines comparing two solved surveys: per-marker offsets, and ids found in only one."""
    lines = ["  id    dx     dy     dz    3-d (cm)"]
    for i, d in sorted(diffs.items()):
        lines.append(
            f"  {i:2d}  {d[0] * 100:6.1f} {d[1] * 100:6.1f} {d[2] * 100:6.1f}  "
            f"{np.linalg.norm(d) * 100:6.1f}"
        )
    if diffs:
        n3 = [float(np.linalg.norm(d)) for d in diffs.values()]
        lines.append(
            f"  {len(diffs)} markers: rms {np.sqrt(np.mean(np.square(n3))) * 100:.1f} cm, "
            f"max {max(n3) * 100:.1f} cm (the two surveys differ by this; independent runs, so "
            "each one's repeatability is about this / sqrt(2))"
        )
    if only_a:
        lines.append(f"  only in the first file: {only_a}")
    if only_b:
        lines.append(f"  only in the second file: {only_b}")
    return lines


def save_depth_correction(result: SurveyResult, path: Path | str) -> bool:
    """Put the fitted depth bias in the Kinect intrinsics file as ``depth_correction``.

    Writes ``{"scale", "offset_m", "scale_sigma", "offset_sigma"}``, read back by
    ``kinect_shm.load_depth_correction``. Returns False (and writes nothing) when the solve
    did not fit the bias or the file does not exist.
    """
    p = Path(path)
    if result.depth_scale_sigma is None or not p.exists():
        return False
    d = json.loads(p.read_text())
    d["depth_correction"] = {
        "scale": result.depth_scale,
        "offset_m": result.depth_offset_m,
        "scale_sigma": result.depth_scale_sigma,
        "offset_sigma": result.depth_offset_sigma,
        "note": "true = scale * measured + offset_m, fitted by survey resolve against the "
        "camera's marker-size scale; recalibrating drops it",
    }
    p.write_text(json.dumps(d, indent=2) + "\n")
    return True


def markers_toml(result: SurveyResult, size_m: float) -> str:
    """Text of a markers.toml (the format ``camcal.load_markers`` reads) from a result."""
    out = [
        "# Written by ledroom.survey. Metres, degrees, room frame.",
        f"size_m = {size_m:.3f}",
        "",
    ]
    for n, v in result.shared.items():
        out.append(f"# {n} = {v:.3f}  (+-{result.shared_sigma[n] * 100:.1f} cm)")
    for i, m in sorted(result.markers.items()):
        s = result.sigma_m[i]
        out += [
            "",
            f"# rms {result.rms_px[i]:.2f} px, +-({s[0] * 100:.1f}, {s[1] * 100:.1f}, "
            f"{s[2] * 100:.1f}) cm",
            "[[marker]]",
            f"id = {i}",
            f"center = [{m.center[0]:.4f}, {m.center[1]:.4f}, {m.center[2]:.4f}]",
            f'kind = "{m.kind}"',
            f"yaw_deg = {m.yaw_deg:.2f}",
        ]
        if m.roll_deg:
            out.append(f"roll_deg = {m.roll_deg:.2f}")
        if m.size_m:
            out.append(f"size_m = {m.size_m:.4f}")
    for i in result.unseen:
        out.append(f"# id {i}: never seen, not written")
    walls = {n: result.shared[n] for n in ("MAX_X", "MAX_Y") if n in result.shared}
    if walls or result.walls:
        out += [
            "",
            "# Fitted wall lines for WallFrame: shared values and slopes k = tan(turn).",
            "[walls]",
        ]
        out += [f"{n} = {v:.4f}" for n, v in walls.items()]
        out += [
            f'"{line}" = {math.tan(math.radians(d)):.6f}' for line, (d, _) in result.walls.items()
        ]
    return "\n".join(out) + "\n"


@dataclass(frozen=True)
class WallFrame:
    """The room's fitted wall lines, to place tape-measured points on them.

    ``shared`` holds the shared values (MAX_X, MAX_Y) and ``slopes`` the fitted lines by name
    ("y=0", "x=MAX_X", "y=MAX_Y"), each a slope k = tan(turn). Meaning as in ``_Problem.centres``:
    a given x lies on the x line named by its shared name (a plain number: the x = 0 wall, slope
    0) as x = g + k_x y; a given y on its y line as y = g + k_y x. A line not listed has slope 0.
    """

    shared: dict[str, float] = field(default_factory=dict)
    slopes: dict[str, float] = field(default_factory=dict)

    def _line(self, axis: str, v) -> tuple[float, float]:
        c = _parse_coord(v)
        if c.free:
            raise ValueError(
                f"{axis} coordinate is empty: want a number, NAME, NAME + c or NAME - c"
            )
        if c.shared is None:
            g = c.value
            name = "y=0" if axis == "y" else "x=0"
        else:
            if c.shared not in self.shared:
                raise ValueError(f"{axis} coordinate {v!r}: {c.shared!r} is not in [walls]")
            g = self.shared[c.shared] + c.value
            name = f"{axis}={c.shared}"
        return g, self.slopes.get(name, 0.0)

    def point(self, x, y) -> tuple[float, float]:
        """Room (x, y) of a point given as tape distances from the walls (survey coordinates)."""
        gx, kx = self._line("x", x)
        gy, ky = self._line("y", y)
        det = 1.0 - kx * ky
        return ((gx + kx * gy) / det, (gy + ky * gx) / det)

    def turn_deg(self, line_name: str) -> float:
        """Degrees the wall turns off square, as ``_Problem.wall_turn``: +atan k on a y line,
        -atan k on an x line; 0 for the x = 0 wall or a line not listed."""
        k = self.slopes.get(line_name, 0.0)
        if line_name.startswith("x="):
            return -math.degrees(math.atan(k))
        return math.degrees(math.atan(k))


def load_walls(path: Path | str) -> WallFrame | None:
    """The ``[walls]`` table of a markers.toml as a WallFrame; None when it has none."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    w = data.get("walls")
    if w is None:
        return None
    slopes = {k: float(v) for k, v in w.items() if k[:2] in ("x=", "y=")}
    shared = {k: float(v) for k, v in w.items() if k not in slopes}
    return WallFrame(shared, slopes)


# --- offline re-solve from the keyframe archive ---------------------------------------


# --- spec check: does the data agree with what the owner stated? ------------------------

SPEC_SIGMA = 3.0  # a given coordinate conflicts when the free fit differs by this many sigma ...
SPEC_MIN_M = 0.03  # ... and by this many metres (a few mm off is soft-constraint territory)
SPEC_NORMAL_DEG = 15.0  # a marker's observed face normal this far from the stated one conflicts
SPEC_YAW_TRIALS = 4  # at most this many walls get the four-yaw refit
SPEC_YAW_GAIN = 0.75  # a yaw fits better when the rms over all corners falls below this share ...
SPEC_YAW_MIN_PX = 0.3  # ... and by at least this many pixels
SPEC_DROP_FRAC = 0.5  # more than this share of a marker's observations gated out as outliers
SPEC_SHARED_MIN_M = 1.0  # MAX_X, MAX_Y or H under this cannot be a room
SPEC_HINT = "fix config/survey.toml or re-check the marker (id, size, position)"


@dataclass(frozen=True)
class SpecConflict:
    """One thing the owner gave that the data contradict (see ``check_spec``)."""

    marker: int | None  # None for a shared value
    topic: str  # coordinate, yaw, normal, geometry, unseen or outliers
    given: str  # what survey.toml says
    data: str  # what the data say
    sigmas: float | None = None  # size of the difference in sigma, where there is one
    diff_m: float | None = None
    diff_deg: float | None = None

    def line(self) -> str:
        who = "shared" if self.marker is None else f"id {self.marker:2d}"
        diff = ""
        if self.diff_m is not None:
            diff += f"; off by {self.diff_m * 100:+.1f} cm"
        if self.diff_deg is not None:
            diff += f"; off by {self.diff_deg:.0f} deg"
        if self.sigmas is not None:
            diff += f" = {self.sigmas:.1f} sigma"
        return f"  {who} {self.topic}: given {self.given}; data say {self.data}{diff}"


def format_spec_check(conflicts: list[SpecConflict]) -> list[str]:
    """Report lines: a prominent SPEC CONFLICTS block, or one line saying there are none."""
    if not conflicts:
        return ["spec check: no conflicts"]
    return [
        f"SPEC CONFLICTS ({len(conflicts)}): the data disagree with config/survey.toml",
        *(c.line() for c in conflicts),
        f"  -> {SPEC_HINT}",
    ]


def _observed_normals(spec, cameras, frames, result) -> dict[int, np.ndarray]:
    """Per marker, the world face normal its observations imply (unit vector).

    Each observation gives IPPE's two solutions; those facing away from the camera are ruled
    out, then the pair is resolved toward the consensus of the other observations, not toward
    the stated orientation, so a wrong yaw cannot pick the solution that confirms it. Camera
    rotations are the starting guess's (consensus over the markers' IPPE solutions, which
    outvotes one wrong marker), not the solved poses: a wrong stated yaw bends the solved
    poses of every frame that sees it, and then the marker's own normal looks right again.
    """
    pix_u = [
        {i: _undistort(cameras[fr.camera], c) for i, c in fr.corners.items() if i in spec.markers}
        for fr in frames
    ]
    Rcw = _initial_guess(spec, cameras, frames, pix_u)[0]
    obs: dict[int, list[list[np.ndarray]]] = {}
    for f, fr in enumerate(frames):
        if f not in Rcw:
            continue
        for i, pix in pix_u[f].items():
            if i not in result.markers:
                continue
            sols = _ippe(pix, cameras[fr.camera].K, spec.side(i))
            facing = [s for s in sols if s[0][:, 2] @ s[1] < 0]  # normal toward the camera
            obs.setdefault(i, []).append([Rcw[f].T @ s[0][:, 2] for s in facing or sols])
    out = {}
    for i, lst in obs.items():
        est = np.mean([o[0] for o in lst], axis=0)  # best-reprojecting solution first
        for _ in range(3):
            est = est / max(np.linalg.norm(est), 1e-9)
            est = np.mean([max(o, key=lambda n: float(n @ est)) for o in lst], axis=0)
        out[i] = est / max(np.linalg.norm(est), 1e-9)
    return out


def _refit_order(spec, result) -> list[tuple[int, int]]:
    """Given coordinates (marker, axis) ordered by how suspect they are, most first.

    Score: the soft-constraint residual in sigmas where there is one, the marker's reprojection
    rms over the median, and a point for the axis along the marker's plane normal.
    """
    rms = [v for v in result.rms_px.values() if v > 0]
    med = max(float(np.median(rms)) if rms else 1.0, 0.1)
    soft = {(c.marker, c.axis): abs(c.residual_m) / c.sigma_m for c in result.constraints}
    scored = []
    for i in result.markers:
        ms = spec.markers[i]
        n = _base_axes(ms)[2]
        plane = 2 if ms.kind != "wall" else int(np.argmax(np.abs(n[:2])))
        for a, c in enumerate(ms.coords):
            if c.free:
                continue
            score = soft.get((i, "xyz"[a]), 0.0) + result.rms_px[i] / med + (a == plane)
            scored.append((score, i, a))
    return [(i, a) for _, i, a in sorted(scored, reverse=True)]


def check_spec(
    spec: SurveySpec,
    cameras: dict[str, Camera],
    frames: list[Frame],
    result: SurveyResult,
    *,
    refits: int = 4,
    include_unseen: bool = True,
    **solve_kw,
) -> list[SpecConflict]:
    """List where the data contradict what the owner gave in ``spec``, for the solve ``result``.

    ``frames`` and ``cameras`` are those that were solved; ``solve_kw`` is what ``_solve_once``
    took (``soft``, ``depth_bias``, ``use_depth``, ``register``, ``refine_intrinsics``). Checks:

    * a given or shared coordinate whose free-fit value differs by over ``SPEC_SIGMA`` sigma
      and ``SPEC_MIN_M``: the ``refits`` most suspect coordinates (``_refit_order``) are each
      released in turn and the survey solved again, so this costs ``refits`` solves; 0 skips it;
    * a floor/ceiling marker whose observed face normal is over ``SPEC_NORMAL_DEG`` off
      vertical; a wall whose observed normal is that far from its stated yaw and for which one
      of the four right-angle yaws solves clearly better (``SPEC_YAW_GAIN``, at most
      ``SPEC_YAW_TRIALS`` walls, 4 solves each wall at most);
    * geometry: a shared MAX_X, MAX_Y or H under ``SPEC_SHARED_MIN_M``, a marker far outside
      the floor-to-ceiling range or on the wrong side of the room for its kind, two markers
      closer than their size;
    * a marker never seen (only with ``include_unseen``; early in a live survey most are), and
      one with more than ``SPEC_DROP_FRAC`` of its observations gated out as outliers.
    """
    out: list[SpecConflict] = []

    def coord_conflict(row: CheckRow, refit: bool) -> None:
        d, sg = row.diff, max(row.sigma, 1e-9)
        if abs(d) > SPEC_SIGMA * sg and abs(d) > SPEC_MIN_M:
            how = "free fit" if refit else "solved"
            out.append(
                SpecConflict(
                    row.marker,
                    "coordinate",
                    f"{row.axis} = {row.given:.3f} m",
                    f"{how} {row.axis} = {row.solved:.3f} m (+-{sg * 100:.1f} cm)",
                    abs(d) / sg,
                    d,
                )
            )

    for row in result.checks:  # coordinates the owner marked ``check`` are already free
        coord_conflict(row, False)
    done = 0
    for i, a in _refit_order(spec, result):
        if done >= refits:
            break
        ms = spec.markers[i]
        c = ms.coords[a]
        coords = list(ms.coords)
        coords[a] = Coord(c.value, c.shared, free=True, check=True)
        freed = replace(spec, markers={**spec.markers, i: replace(ms, coords=tuple(coords))})
        done += 1
        try:
            res2 = _solve_once(freed, cameras, frames, **solve_kw)
        except (ValueError, np.linalg.LinAlgError):
            continue
        for row in res2.checks:
            if row.marker == i and row.axis == "xyz"[a]:
                coord_conflict(row, True)
    # orientation against the observed face normal
    walls: list[tuple[float, int]] = []  # walls whose single-view normals disagree, to confirm
    for i, n in _observed_normals(spec, cameras, frames, result).items():
        ms = spec.markers[i]
        want = _base_axes(ms)[2] if ms.kind == "wall" else np.array(_NORMALS[ms.kind])
        ang = math.degrees(math.acos(min(1.0, max(-1.0, float(n @ want)))))
        if ang <= SPEC_NORMAL_DEG:
            continue
        if ms.kind == "wall":
            walls.append((ang, i))
        else:
            tilt = math.degrees(math.acos(min(1.0, abs(float(n[2])))))
            out.append(
                SpecConflict(
                    i, "normal", f"{ms.kind} marker (normal vertical)",
                    f"face normal is {tilt:.0f} deg off vertical"
                    + ("" if n[2] * want[2] > 0 else ", facing the wrong way"), None, None, ang,
                )
            )  # fmt: skip
    # A wall's normal from single views is ambiguous (IPPE's two solutions) for small, far
    # markers, and a wrong yaw bends the neighbours' solution too, so a disagreement is only
    # reported when solving again with the best of the four right-angle yaws lowers the rms.
    if walls:
        work = spec
        try:
            base = _solve_once(work, cameras, frames, **solve_kw).rms_all_px
        except (ValueError, np.linalg.LinAlgError):
            walls = []
        for _, i in sorted(walls, reverse=True)[:SPEC_YAW_TRIALS]:  # most off first
            ms = work.markers[i]
            best = None
            for yaw in (0.0, 90.0, 180.0, 270.0):
                if abs((yaw - ms.yaw_deg + 180.0) % 360.0 - 180.0) < 1.0:
                    continue
                trial = replace(work, markers={**work.markers, i: replace(ms, yaw_deg=yaw)})
                try:
                    rms = _solve_once(trial, cameras, frames, **solve_kw).rms_all_px
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if best is None or rms < best[0]:
                    best = (rms, yaw, trial)
            if best and best[0] < SPEC_YAW_GAIN * base and base - best[0] > SPEC_YAW_MIN_PX:
                diff = abs((best[1] - ms.yaw_deg + 180.0) % 360.0 - 180.0)
                out.append(
                    SpecConflict(
                        i, "yaw", f"wall yaw {ms.yaw_deg:.0f} deg",
                        f"yaw {best[1]:.0f} deg fits (rms {base:.2f} -> {best[0]:.2f} px)",
                        None, None, diff,
                    )
                )  # fmt: skip
                work, base = best[2], best[0]  # judge the next wall with this one corrected
    # kind and geometry
    for name in ("MAX_X", "MAX_Y", "H"):
        v = result.shared.get(name)
        if v is not None and v < SPEC_SHARED_MIN_M:
            out.append(
                SpecConflict(
                    None,
                    "geometry",
                    f"{name} is the room's extent",
                    f"{name} solves to {v:.2f} m" + (" (negative)" if v < 0 else " (under 1 m)"),
                )
            )
    H = result.shared.get("H")
    if H is None:
        ceil = [m.center[2] for m in result.markers.values() if m.kind == "ceiling"]
        H = float(np.median(ceil)) if ceil else None
    for i, m in sorted(result.markers.items()):
        z = m.center[2]
        bad = None
        if z < -0.1 or (H is not None and z > H + 0.1):
            bad = f"z = {z:.2f} m is outside the room (floor 0, ceiling {H or float('nan'):.2f})"
        elif m.kind == "floor" and z > 0.5:
            bad = f"a floor marker at z = {z:.2f} m"
        elif m.kind == "ceiling" and H is not None and z < H - 0.5:
            bad = f"a ceiling marker at z = {z:.2f} m, ceiling at {H:.2f} m"
        if bad:
            out.append(SpecConflict(i, "geometry", f"kind {m.kind}", bad))
    ids = sorted(result.markers)
    for k, i in enumerate(ids):
        for j in ids[k + 1 :]:
            d = float(np.linalg.norm(np.array(result.markers[i].center) - result.markers[j].center))
            if d < max(spec.side(i), spec.side(j)):
                out.append(
                    SpecConflict(
                        i, "geometry", f"id {i} and id {j} are separate markers",
                        f"centres {d * 100:.1f} cm apart, under the marker size", None, d,
                    )
                )  # fmt: skip
    if include_unseen:
        for i in result.unseen:
            out.append(SpecConflict(i, "unseen", "marker is in the room", "never detected"))
    for i, n_drop in sorted(result.dropped_obs.items()):
        total = n_drop + result.n_keyframes.get(i, 0)
        if n_drop / total > SPEC_DROP_FRAC:
            out.append(
                SpecConflict(
                    i,
                    "outliers",
                    "id, size and position as in the file",
                    f"{n_drop} of {total} observations gated out as outliers",
                )
            )
    return out


def resolve(
    config_dir: Path,
    *,
    survey_path: Path | None = None,
    intrinsics_dir: Path | None = None,
    cv_folds: int = 0,
    use_depth: bool = True,
    keyframes: Path | None = None,
    bootstrap: int = 0,
    refine_intrinsics: bool = False,
    register: bool = False,
) -> tuple[list[str], SurveyResult | None]:
    """Re-detect markers in the archived keyframe images and solve again (report lines, result).

    ``config_dir/survey_frames.json`` lists the keyframes; each row's ``image`` (JPEG) and
    ``depth_png`` (16-bit, mm) are read from ``config_dir``, so new lens calibrations
    (``intrinsics_dir``, default ``config_dir/cameras``) and new detection or depth code apply
    to the old frames. A row without an image falls back to its stored corners and depth.
    """
    import cv2

    from ledroom import camcal

    survey_path = survey_path or config_dir / "survey.toml"
    if not survey_path.exists():
        survey_path = camcal.CONFIG_DIR / "survey.example.toml"
    spec = load_survey(survey_path)
    intr_dir = intrinsics_dir or config_dir / "cameras"
    rows = json.loads((keyframes or config_dir / "survey_frames.json").read_text())
    cams: dict[str, Camera] = {}
    frames: list[Frame] = []
    notes = [f"survey file {survey_path}, intrinsics {intr_dir}"]
    redetected = fallback = 0
    for d in rows:
        name = d["camera"]
        if name not in cams:
            intr = camcal.load_intrinsics(intr_dir / f"{name}.json")
            cams[name] = Camera(name, intr.K, intr.dist)
        cam = cams[name]
        img_path = config_dir / d["image"] if d.get("image") else None
        if img_path is not None and img_path.exists():
            det = camcal.detect_room_markers(cv2.imread(str(img_path)))
            room = {i: c for i, c in det.items() if i in spec.markers}
            room, _ = camcal.screen_detections(room, cam.K, cam.dist)
            if not room:
                continue
            dep = info = None
            png = config_dir / d["depth_png"] if d.get("depth_png") else None
            if use_depth and png is not None and png.exists():
                depth_mm = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
                dep, info = {}, {}
                for i, c in room.items():
                    fit = marker_plane_depths(depth_mm, c, cam.K, cam.dist)
                    if fit is not None:
                        dep[i] = fit.depths
                        info[i] = {
                            "valid": fit.n_pixels,
                            "inliers": fit.n_inliers,
                            "rms_mm": fit.rms_m * 1000.0,
                            "grad": fit.grad.tolist(),
                        }
            frames.append(
                Frame(name, room, dep or None, info or None, d["image"], d.get("depth_png"))
            )
            redetected += 1
        else:
            fallback += 1
            corners = {int(i): np.array(c) for i, c in d["corners"].items()}
            dep = (
                {int(i): np.array(v) for i, v in d["depth"].items()}
                if use_depth and d.get("depth")
                else None
            )
            sig = (
                {int(i): np.array(v) for i, v in d["sigma_px"].items()}
                if d.get("sigma_px")
                else None
            )
            frames.append(Frame(name, corners, dep, sigma_px=sig, n_avg=d.get("n_avg", 1)))
    notes.append(
        f"{len(frames)} keyframes: {redetected} re-detected from images, {fallback} from stored "
        f"corners; depth {'on' if use_depth else 'off'}"
    )
    if len(frames) < 2:
        return notes + ["too few keyframes to solve"], None
    result = solve_survey(
        spec,
        cams,
        frames,
        use_depth=use_depth,
        depth_bias=use_depth,
        soft=True,
        outlier_rounds=3,
        refine_intrinsics=refine_intrinsics,
        register=register and use_depth,
    )
    conflicts = check_spec(
        spec,
        cams,
        frames,
        result,
        refits=6,
        use_depth=use_depth,
        depth_bias=use_depth,
        soft=True,
        refine_intrinsics=refine_intrinsics,
        register=register and use_depth,
    )
    lines = notes + format_spec_check(conflicts) + format_report(result)
    if cv_folds:
        # More folds than keyframes cannot be dealt: cap K at the keyframe count (leave-one-out)
        # rather than lose the whole report to cross_validate's ValueError.
        k = min(cv_folds, len(frames))
        if k < 2:
            lines.append(f"  cross-validation: needs 2+ keyframes, have {len(frames)}")
        else:
            if k < cv_folds:
                lines.append(f"  cross-validation: {len(frames)} keyframes, K lowered to {k}")
            cv = cross_validate(
                spec, cams, frames, k, use_depth=use_depth, depth_bias=use_depth, soft=True
            )
            lines += format_cv(cv)
    if bootstrap:
        lines += format_bootstrap(
            bootstrap_survey(
                spec,
                cams,
                frames,
                bootstrap,
                base=result,
                use_depth=use_depth,
                depth_bias=use_depth,
                soft=True,
            )
        )
    return lines, result


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point of the survey module; returns the process exit code."""
    import argparse

    from ledroom import camcal

    ap = argparse.ArgumentParser(
        prog="python3 -m ledroom.survey", description=__doc__.split("\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    rs = sub.add_parser("resolve", help="re-detect archived keyframes and solve again")
    rs.add_argument("--config", type=Path, default=camcal.CONFIG_DIR)
    rs.add_argument("--survey", type=Path, help="default: <config>/survey.toml")
    rs.add_argument("--intrinsics-dir", type=Path, help="default: <config>/cameras")
    rs.add_argument("--cv", type=int, default=0, metavar="K", help="K-fold cross-validation")
    rs.add_argument(
        "--refine-intrinsics", action="store_true", help="solve fx fy cx cy k1 k2 per camera"
    )
    rs.add_argument("--register", action="store_true", help="solve the depth-to-colour shift")
    rs.add_argument("--no-depth", action="store_true", help="ignore the archived depth")
    rs.add_argument(
        "--bootstrap",
        type=int,
        default=100,
        metavar="N",
        help="N cluster-bootstrap replicates for 95%% intervals (0 = off; default 100)",
    )
    rs.add_argument(
        "--out", type=Path, help="report text file (default: <config>/survey_report.txt)"
    )
    rs.add_argument("--write", action="store_true", help="also write <config>/markers.survey.toml")
    args = ap.parse_args(argv)
    lines, result = resolve(
        args.config,
        survey_path=args.survey,
        intrinsics_dir=args.intrinsics_dir,
        cv_folds=args.cv,
        use_depth=not args.no_depth,
        bootstrap=args.bootstrap,
        refine_intrinsics=args.refine_intrinsics,
        register=args.register,
    )
    print("\n".join(lines))
    out = args.out or args.config / "survey_report.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    if args.write and result is not None:
        spec = load_survey(args.survey or args.config / "survey.toml")
        dest = args.config / "markers.survey.toml"
        dest.write_text(markers_toml(result, spec.size_m))
        print(f"wrote {dest}")
        kin = (args.intrinsics_dir or args.config / "cameras") / "kinect.json"
        if save_depth_correction(result, kin):
            print(f"wrote depth_correction to {kin}")
    return 0 if result is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
