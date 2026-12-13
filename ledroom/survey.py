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

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ledroom.camcal import Marker, marker_axes

HUBER = 1.5  # Huber threshold, in units of sigma
ROLL_SIGMA_DEG = 2.0  # prior on a wall marker's in-plane roll ("upright, give or take")
PX_SIGMA = 0.5  # reprojection residual scale, px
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
    return PlaneFit(depths, int(len(z)), int(best.sum()), rms, n)


# --- the owner's constraints ----------------------------------------------------------


@dataclass(frozen=True)
class Coord:
    """One coordinate of a marker centre: a fixed number, ``shared + value``, or free."""

    value: float = 0.0
    shared: str | None = None
    free: bool = False


@dataclass(frozen=True)
class MarkerSpec:
    """A marker's kind, orientation yaw (walls, fixed) and what is known of its centre."""

    id: int
    kind: str  # "wall", "floor" or "ceiling"
    yaw_deg: float
    coords: tuple[Coord, Coord, Coord]


@dataclass
class SurveySpec:
    size_m: float  # side of the printed black square, room markers
    source_size_m: float  # side of the source tags (ids 20-25), nominal
    shared: dict[str, float]  # shared unknowns with a starting guess
    markers: dict[int, MarkerSpec]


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


def load_survey(path: Path | str) -> SurveySpec:
    """Read survey.toml. A marker key left out (x, y or z) is a free unknown."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    shared = {k: float(v) for k, v in data.get("shared", {}).items()}
    markers: dict[int, MarkerSpec] = {}
    for m in data.get("marker", []):
        kind = m["kind"]
        if kind not in _NORMALS:
            raise ValueError(f"marker {m['id']}: kind must be wall, floor or ceiling")
        coords = tuple(_parse_coord(m.get(a)) for a in "xyz")
        for c in coords:
            if c.shared is not None and c.shared not in shared:
                raise ValueError(f"marker {m['id']}: {c.shared!r} is not in [shared]")
        markers[int(m["id"])] = MarkerSpec(int(m["id"]), kind, float(m.get("yaw_deg", 0.0)), coords)
    return SurveySpec(
        float(data.get("size_m", 0.15)), float(data.get("source_size_m", 0.10)), shared, markers
    )


# --- inputs and outputs ---------------------------------------------------------------


@dataclass(frozen=True)
class Camera:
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


@dataclass
class SurveyResult:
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
        (f, i): _ippe(pix_u[f][i], cams[fr.camera].K, spec.size_m)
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
                if c.shared == n:
                    votes.append(cen[i][a] - c.value)
        if votes:
            sh[n] = float(np.mean(votes))
    return Rcw, phi, cen, cams_c, sh


# --- the problem ----------------------------------------------------------------------


class _Problem:
    """Index bookkeeping, residuals and Jacobian of the survey."""

    def __init__(self, spec, cams, frames, pix_u, depth, init, px_sigma):
        Rcw, phi0, cen0, camc, shared0 = init
        self.spec, self.px_sigma = spec, px_sigma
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
            self.half[k] = spec.size_m / 2.0
            for a, c in enumerate(ms.coords):
                if c.free:
                    self.c_free[k, a] = npar
                    p0.append(float(cen0[i][a]))
                    npar += 1
                elif c.shared is None:
                    self.c_const[k, a] = c.value
                else:
                    self.c_const[k, a] = c.value
                    self.c_sidx[k, a] = 6 * F + self.snames.index(c.shared)
            self.phi_idx[k] = npar
            p0.append(float(phi0.get(i, 0.0)))
            npar += 1
            self.roll_prior[k] = ms.kind == "wall"
        self.p0 = np.array(p0, dtype=float)
        self.right0, self.up0, self.n0 = map(np.array, (right0, up0, n0))
        self.nxr0 = np.cross(self.n0, self.right0)
        self.nxu0 = np.cross(self.n0, self.up0)
        # observations
        o_f, o_m, pix, dep, fx, fy, cx, cy = [], [], [], [], [], [], [], []
        for f in self.fids:
            K = cams[frames[f].camera].K
            for i in pix_u[f]:
                if i not in mpos:
                    continue
                o_f.append(fpos[f]), o_m.append(mpos[i]), pix.append(pix_u[f][i])
                dep.append(depth[f].get(i, np.zeros(4)) if depth[f] else np.zeros(4))
                fx.append(K[0, 0]), fy.append(K[1, 1]), cx.append(K[0, 2]), cy.append(K[1, 2])
        self.o_f, self.o_m = np.array(o_f), np.array(o_m)
        self.o_pix, self.o_dep = np.array(pix), np.array(dep, dtype=float)
        self.o_k = np.array([fx, fy, cx, cy]).T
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
                mpos[i] for i in self.mids if any(c.shared == name for c in spec.markers[i].coords)
            ]
            self.aff[6 * F + s] = (
                np.concatenate([by_m[k] for k in users]) if users else np.zeros(0, int)
            )
        for k in range(M):
            for a in range(3):
                if self.c_free[k, a] >= 0:
                    self.aff[self.c_free[k, a]] = by_m[k]
            self.aff[self.phi_idx[k]] = by_m[k]

    # -- model --
    def centres(self, p):
        sidx = np.maximum(self.c_sidx, 0)
        c = self.c_const + np.where(self.c_sidx >= 0, p[sidx], 0.0)
        return c + np.where(self.c_free >= 0, p[np.maximum(self.c_free, 0)], 0.0)

    def resid(self, p, idx):
        """(len(idx), 12) normalised residuals: 8 reprojection, 4 depth."""
        fk, mk = self.o_f[idx], self.o_m[idx]
        pf = p[: 6 * self.F].reshape(-1, 6)[fk]
        R, t = _rodrigues(pf[:, :3]), pf[:, 3:]
        cen = self.centres(p)[mk]
        ph = p[self.phi_idx[mk]]
        c, s = np.cos(ph)[:, None], np.sin(ph)[:, None]
        right = self.right0[mk] * c + self.nxr0[mk] * s
        up = self.up0[mk] * c + self.nxu0[mk] * s
        h = self.half[mk][:, None, None]
        W = cen[:, None, :] + h * (
            _LX[None, :, None] * right[:, None, :] + _LY[None, :, None] * up[:, None, :]
        )
        Xc = np.einsum("nij,nkj->nki", R, W) + t[:, None, :]
        z = np.maximum(Xc[..., 2], 1e-3)
        k = self.o_k[idx]
        u = k[:, 0:1] * Xc[..., 0] / z + k[:, 2:3]
        v = k[:, 1:2] * Xc[..., 1] / z + k[:, 3:4]
        out = np.zeros((len(idx), 4, 3))
        out[..., 0] = (u - self.o_pix[idx][..., 0]) / self.px_sigma
        out[..., 1] = (v - self.o_pix[idx][..., 1]) / self.px_sigma
        d = self.o_dep[idx]
        out[..., 2] = np.where(d > 0, (Xc[..., 2] - d) / depth_sigma(d), 0.0)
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
        w, g = np.zeros(self.npar), np.zeros(self.npar)
        sig = math.radians(ROLL_SIGMA_DEG)
        for k in np.flatnonzero(self.roll_prior):
            j = self.phi_idx[k]
            w[j] = 1.0 / sig**2
            g[j] = p[j] / sig**2
        return w, g

    def cost(self, p, r):
        w, _ = self.prior(p)
        return _rho(r) + 0.5 * float(np.sum(w * p * p))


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


def solve_survey(
    spec: SurveySpec,
    cameras: dict[str, Camera],
    frames: list[Frame],
    *,
    px_sigma: float = PX_SIGMA,
    max_iter: int = 60,
    use_depth: bool = True,
) -> SurveyResult:
    """Solve the markers named in ``spec`` from ``frames``. See the module doc."""
    pix_u: list[dict[int, np.ndarray]] = []
    depth: list[dict[int, np.ndarray] | None] = []
    for fr in frames:
        cam = cameras[fr.camera]
        pix_u.append({i: _undistort(cam, c) for i, c in fr.corners.items() if i in spec.markers})
        depth.append(fr.depth if (use_depth and fr.depth) else None)
    init = _initial_guess(spec, cameras, frames, pix_u)
    if not init[0]:
        raise ValueError("survey: no frame sees a marker whose orientation is known")
    prob = _Problem(spec, cameras, frames, pix_u, depth, init, px_sigma)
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
        A = Jw.T @ Jw + np.diag(pw)
        g = Jw.T @ rw + pg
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
    A = Jw.T @ Jw + np.diag(pw)
    # a tiny ridge: a direction the data cannot fix (a marker group tied to the rest by no
    # known z, say) then shows as an enormous sigma, not as a confident zero
    cov = np.linalg.inv(A + 1e-9 * np.eye(prob.npar))
    nres = int(np.count_nonzero(prob.o_dep > 0)) + 8 * prob.n_obs
    chi2 = float(np.sum((r.ravel() * sw) ** 2))
    cov *= max(1.0, chi2 / max(nres - prob.npar, 1))
    cen = prob.centres(p)
    shared = {n: float(p[6 * F + k]) for k, n in enumerate(prob.snames)}
    shared_sigma = {
        n: float(math.sqrt(max(cov[6 * F + k, 6 * F + k], 0.0))) for k, n in enumerate(prob.snames)
    }
    markers, rms, sigma, cov_xy = {}, {}, {}, {}
    rr = r.reshape(-1, 4, 3)
    px_err = np.hypot(rr[..., 0], rr[..., 1]) * prob.px_sigma  # px, per corner
    for k, i in enumerate(prob.mids):
        ms = spec.markers[i]
        phi = float(p[prob.phi_idx[k]])
        if ms.kind == "wall":
            mk = Marker(i, tuple(map(float, cen[k])), "wall", ms.yaw_deg, math.degrees(phi))
        else:
            yaw = phi if ms.kind == "floor" else -phi
            mk = Marker(i, tuple(map(float, cen[k])), ms.kind, math.degrees(yaw) % 360.0)
        markers[i] = mk
        sel = prob.o_m == k
        rms[i] = float(np.sqrt(np.mean(px_err[sel] ** 2)))
        Mc = np.zeros((3, prob.npar))
        for a in range(3):
            if prob.c_free[k, a] >= 0:
                Mc[a, prob.c_free[k, a]] = 1.0
            if prob.c_sidx[k, a] >= 0:
                Mc[a, prob.c_sidx[k, a]] = 1.0
        C = Mc @ cov @ Mc.T
        sigma[i] = tuple(float(math.sqrt(max(C[a, a], 0.0))) for a in range(3))
        cov_xy[i] = C[:2, :2]
    dep = r.reshape(-1, 4, 3)[..., 2]
    have = prob.o_dep > 0
    depth_rms = (
        float(np.sqrt(np.mean((dep[have] * depth_sigma(prob.o_dep[have])) ** 2)))
        if have.any()
        else 0.0
    )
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
    )


# --- output ---------------------------------------------------------------------------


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
    return lines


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
    for i in result.unseen:
        out.append(f"# id {i}: never seen, not written")
    return "\n".join(out) + "\n"
