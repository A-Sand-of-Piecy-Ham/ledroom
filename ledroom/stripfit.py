"""Room positions of the LED strip from one camera's view of it (M17).

The strip hangs at one height z along two walls that meet at a corner: some
LEDs on wall A, the rest on wall B. Each wall is a vertical plane known from
the survey (a wall marker's centre and facing). With the camera's pose from
the room markers, a model with four unknowns predicts every LED's pixel:

    z          strip height, metres
    i_corner   the (fractional) LED index at the corner line of A and B
    pitch      metres between neighbouring LEDs
    first      "a" or "b", the wall LED 0 is on

`fit_strip` finds them from the per-LED centroids that `calib.capture_track`
measures (one LED lit at a time). No tape measure: the markers give the scale,
and the strip's length comes out as pitch * (count - 1), a check against the
known length.

Plain numpy only; cv2 is not needed (tests run without it). Pixel convention
is OpenCV's: R, t map room to camera (x_cam = R @ x_room + t), camera axes
x right, y down, z forward; dist is OpenCV's (k1, k2, p1, p2[, k3]).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .camcal import Marker

MIN_SEEN = 10  # fewer seen LEDs than this: fit_strip refuses

_Z_STEP = 0.01  # coarse z grid of the global search, metres
_KEEP_PER_FIRST = 2  # coarse candidates per wall order that get a full refinement
_BEHIND_WALL_M = 0.05  # a ray hit this far behind the corner line is not on the strip
_BIG_PX = 1e3  # residual for a point behind the camera
_CAP_PX = 10.0  # per-LED error cap when comparing whole fits (so outliers do not decide)


@dataclass(frozen=True)
class Wall:
    """A vertical wall plane."""

    point: tuple[float, float, float]  # any point on the plane, room frame, metres
    inward: tuple[float, float, float]  # unit horizontal normal pointing into the room


@dataclass(frozen=True)
class StripModel:
    """The strip's shape: two walls meeting at a corner, at one height z (see module doc)."""

    wall_a: Wall
    wall_b: Wall
    z: float
    i_corner: float
    pitch: float
    first: str  # "a" or "b"


@dataclass(frozen=True)
class StripFit:
    """A fitted StripModel with its reprojection error and how many LEDs it was fitted to."""

    model: StripModel
    rms_px: float  # RMS reprojection error over the inliers
    n_seen: int  # LEDs with a centroid (non-NaN rows of uv)
    n_used: int  # inliers among them
    inliers: np.ndarray  # (count,) bool; False for unseen LEDs and for outliers


def _det(a: Wall, b: Wall) -> float:
    return a.inward[0] * b.inward[1] - a.inward[1] * b.inward[0]


def wall_from_marker(marker: Marker) -> Wall:
    """The wall a wall marker is on: through marker.center, inward = (cos yaw, sin yaw, 0).

    Raises ValueError when marker.kind is not "wall".
    """
    if marker.kind != "wall":
        raise ValueError(f"marker {marker.id} is a {marker.kind!r} marker, not a wall marker")
    yaw = math.radians(marker.yaw_deg)
    point = (float(marker.center[0]), float(marker.center[1]), float(marker.center[2]))
    return Wall(point, (math.cos(yaw), math.sin(yaw), 0.0))


def corner(wall_a: Wall, wall_b: Wall, z: float) -> np.ndarray:
    """(3,) the point on both walls at height z.

    Raises ValueError when the walls are parallel (|inward_a x inward_b| < 1e-6).
    """
    if abs(_det(wall_a, wall_b)) < 1e-6:
        raise ValueError("walls are parallel")
    na = np.asarray(wall_a.inward[:2], dtype=float)
    nb = np.asarray(wall_b.inward[:2], dtype=float)
    rhs = [na @ np.asarray(wall_a.point[:2], float), nb @ np.asarray(wall_b.point[:2], float)]
    xy = np.linalg.solve(np.array([na, nb]), rhs)
    return np.array([xy[0], xy[1], float(z)])


def along(wall: Wall, other: Wall) -> np.ndarray:
    """(3,) unit horizontal direction in ``wall`` pointing away from ``other``.

    Perpendicular to wall.inward, z component 0, and dot(result, other.inward) > 0.
    Raises ValueError when the walls are parallel.
    """
    if abs(_det(wall, other)) < 1e-6:
        raise ValueError("walls are parallel")
    n = wall.inward
    d = np.array([-n[1], n[0], 0.0])
    d /= np.linalg.norm(d)
    return d if d @ np.asarray(other.inward, float) > 0 else -d


def strip_points(model: StripModel, count: int) -> np.ndarray:
    """(count, 3) room positions of LEDs 0..count-1 under ``model``.

    LED i is at arc distance s = (i - i_corner) * pitch from the corner C =
    corner(wall_a, wall_b, z). With first == "a": s < 0 is on wall A at
    C + (-s) * along(A, B); s >= 0 is on wall B at C + s * along(B, A). With
    first == "b" the walls swap roles. So neighbours are exactly pitch apart
    along the strip, every point has height z, and an i_corner outside
    [0, count - 1] puts the whole strip on one wall.
    Raises ValueError when first is not "a" or "b".
    """
    if model.first not in ("a", "b"):
        raise ValueError(f"first must be 'a' or 'b', got {model.first!r}")
    w1, w2 = (model.wall_a, model.wall_b) if model.first == "a" else (model.wall_b, model.wall_a)
    c = corner(model.wall_a, model.wall_b, model.z)
    s = (np.arange(count) - model.i_corner) * model.pitch
    on_first = c + (-s)[:, None] * along(w1, w2)
    on_second = c + s[:, None] * along(w2, w1)
    return np.where((s < 0)[:, None], on_first, on_second)


def strip_path(model: StripModel, count: int) -> list[list[float]]:
    """The room.toml ``leds.path`` polyline for ``model``: [[x, y], ...].

    [LED 0, corner, LED count-1] in the floor plane, or [LED 0, LED count-1]
    when i_corner <= 0 or >= count - 1 (all on one wall).
    Invariant: leds.led_positions(strip_path(m, n), n) == strip_points(m, n)[:, :2].
    """
    pts = strip_points(model, count)
    ends = [pts[0, :2].tolist(), pts[-1, :2].tolist()]
    if 0 < model.i_corner < count - 1:
        c = corner(model.wall_a, model.wall_b, model.z)
        return [ends[0], c[:2].tolist(), ends[1]]
    return ends


def _distort(x: np.ndarray, y: np.ndarray, dist: np.ndarray | None):
    """Normalized (x, y) -> distorted, OpenCV's model."""
    if dist is None or np.size(dist) == 0:
        return x, y
    d = np.zeros(5)
    d[: min(5, np.size(dist))] = np.ravel(dist)[:5]
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    rad = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return xd, yd


def project(
    points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, dist: np.ndarray | None
) -> np.ndarray:
    """(N, 2) pixels of room points (N, 3), like cv2.projectPoints; NaN rows behind the camera.

    dist None or empty means no distortion; 4 or 5 coefficients (k1, k2, p1, p2[, k3]).
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    xc = pts @ np.asarray(R, float).T + np.asarray(t, float).reshape(3)
    behind = xc[:, 2] <= 1e-9
    zc = np.where(behind, 1.0, xc[:, 2])
    xd, yd = _distort(xc[:, 0] / zc, xc[:, 1] / zc, dist)
    K = np.asarray(K, float)
    uv = np.stack([K[0, 0] * xd + K[0, 1] * yd + K[0, 2], K[1, 1] * yd + K[1, 2]], axis=1)
    uv[behind] = np.nan
    return uv


def _rays(uv: np.ndarray, R: np.ndarray, K: np.ndarray, dist: np.ndarray | None) -> np.ndarray:
    """(N, 3) room-frame ray directions through pixels (distortion removed iteratively)."""
    K = np.asarray(K, float)
    yd = (uv[:, 1] - K[1, 2]) / K[1, 1]
    xd = (uv[:, 0] - K[0, 2] - K[0, 1] * yd) / K[0, 0]
    x, y = xd.copy(), yd.copy()
    if dist is not None and np.size(dist):
        for _ in range(10):  # fixed-point iteration, as cv2.undistortPoints does
            dx, dy = _distort(x, y, dist)
            x, y = x - (dx - xd), y - (dy - yd)
    rays = np.stack([x, y, np.ones_like(x)], axis=1)
    return rays @ np.asarray(R, float)  # R.T @ ray, row-wise


def view_rms(
    model: StripModel,
    views: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    K: np.ndarray,
    dist: np.ndarray | None,
) -> list[float]:
    """RMS reprojection error (px) of ``model`` in each view, over that view's inliers.

    Inliers per view follow fit_strip's rule (error <= max(5 px, 3 x median)); NaN
    when a view has no seen LED. For the per-view report of a multi-view fit (M18).
    """
    out = []
    for uv, R, t in views:
        uv = np.asarray(uv, dtype=float)
        idx = np.nonzero(~np.isnan(uv).any(axis=1))[0]
        if len(idx) == 0:
            out.append(float("nan"))
            continue
        pred = project(strip_points(model, len(uv)), R, t, K, dist)[idx]
        e = np.linalg.norm(pred - uv[idx], axis=1)
        e = np.where(np.isnan(e), _BIG_PX, e)
        use = e <= max(5.0, 3.0 * float(np.median(e)))
        out.append(float(np.sqrt(np.mean(e[use] ** 2))) if use.any() else float("inf"))
    return out


def fit_strip(
    uv: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray | None,
    wall_a: Wall,
    wall_b: Wall,
    z_range: tuple[float, float],
    pitch: float | None = None,
    pitch_range: tuple[float, float] = (0.008, 0.040),
) -> StripFit:
    """Fit a StripModel to measured LED centroids uv (count, 2), NaN rows unseen.

    Minimises the reprojection error of strip_points over z in z_range,
    i_corner anywhere in [-count, 2 * count], pitch (held fixed when given, else
    in pitch_range) and both values of first; returns the better first.
    Robust: after a fit, seen LEDs whose error exceeds max(5 px, 3 x median
    error) are outliers, and the model is fitted again on the rest, once.
    Must not depend on a starting guess: the search covers the whole ranges.
    Raises ValueError when fewer than MIN_SEEN LEDs are seen.
    """
    return fit_strip_views([(uv, R, t)], K, dist, wall_a, wall_b, z_range, pitch, pitch_range)


def fit_strip_views(
    views: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    K: np.ndarray,
    dist: np.ndarray | None,
    wall_a: Wall,
    wall_b: Wall,
    z_range: tuple[float, float],
    pitch: float | None = None,
    pitch_range: tuple[float, float] = (0.008, 0.040),
) -> StripFit:
    """fit_strip over several views of one strip (M18): views are (uv, R, t) triples.

    Each view has its own camera pose (R, t) and its own (count, 2) centroids with
    NaN for LEDs it did not see; K and dist are shared. The residuals of all views
    are pooled, with fit_strip's search and outlier pass (the outlier rule works on
    the pooled errors). Result: n_seen counts LEDs seen in any view, n_used LEDs
    that are an inlier in any view, `inliers` is (count,) over those, rms_px is
    over all inlier observations. Raises ValueError when no views are given, when
    their counts differ, or when fewer than MIN_SEEN LEDs are seen in all views.
    """
    if not views:
        raise ValueError("no views")
    views = [
        (np.asarray(u, float), np.asarray(R, float), np.asarray(t, float).reshape(3))
        for u, R, t in views
    ]
    count = len(views[0][0])
    if any(len(u) != count for u, _, _ in views):
        raise ValueError("views disagree on the LED count")
    idx_list = [np.nonzero(~np.isnan(u).any(axis=1))[0] for u, _, _ in views]
    idx = np.concatenate(idx_list)  # LED index of each observation, all views
    n_leds_seen = len(np.unique(idx))
    if n_leds_seen < MIN_SEEN:
        raise ValueError(f"only {n_leds_seen} LEDs seen; need at least {MIN_SEEN}")
    uv_obs = np.concatenate([u[ix] for (u, _, _), ix in zip(views, idx_list, strict=True)])
    z_lo, z_hi = sorted(float(v) for v in z_range)
    ic_lo, ic_hi = -float(count), 2.0 * count
    p_lo, p_hi = pitch_range
    i_seen = idx.astype(float)

    def predict(m: StripModel) -> np.ndarray:
        pts = strip_points(m, count)
        return np.concatenate(
            [project(pts, R, t, K, dist)[ix] for (_, R, t), ix in zip(views, idx_list, strict=True)]
        )

    def errors(m: StripModel) -> np.ndarray:
        """Pixel error of every observation (BIG for a point behind the camera)."""
        e = np.linalg.norm(predict(m) - uv_obs, axis=1)
        return np.where(np.isnan(e), _BIG_PX, e)

    # Each seen LED's ray meets both wall planes once, at a height and a distance q from
    # the corner line; neither depends on the model, so they are computed once.
    c0 = corner(wall_a, wall_b, 0.0)
    q_parts: dict[str, list] = {"a": [], "b": []}
    h_parts: dict[str, list] = {"a": [], "b": []}
    for (u, R, t), ix in zip(views, idx_list, strict=True):
        cam = -R.T @ t
        rays = _rays(u[ix], R, K, dist)
        for key, w, o in (("a", wall_a, wall_b), ("b", wall_b, wall_a)):
            n = np.asarray(w.inward, float)
            den = rays @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                tt = (n @ (np.asarray(w.point, float) - cam)) / den
            ok = (np.abs(den) > 1e-9) & (tt > 0)
            h = cam + tt[:, None] * rays
            q = (h - c0) @ along(w, o)
            ok &= q > -_BEHIND_WALL_M
            q_parts[key].append(q)
            h_parts[key].append(np.where(ok, h[:, 2], np.nan))
    hits = {k: (np.concatenate(q_parts[k]), np.concatenate(h_parts[k])) for k in ("a", "b")}

    def start(first: str, z: float):
        """(i_corner, pitch) from a robust line fit of arc distance against LED index."""
        qa, ha = hits["a"]
        qb, hb = hits["b"]
        ea = np.where(np.isnan(ha), np.inf, np.abs(ha - z))
        eb = np.where(np.isnan(hb), np.inf, np.abs(hb - z))
        use_a = ea <= eb
        valid = np.isfinite(np.minimum(ea, eb))
        q = np.where(use_a, qa, qb)
        on_first = use_a if first == "a" else ~use_a
        s = np.where(on_first, -q, q)
        w = valid.copy()
        p, b = (pitch or 0.5 * (p_lo + p_hi)), 0.0
        for _ in range(3):
            if w.sum() < 3:
                return None
            if pitch is None:
                p = float(np.polyfit(i_seen[w], s[w], 1)[0])
                p = min(max(p, p_lo), p_hi)
            else:
                p = pitch
            b = float(np.mean(s[w] - p * i_seen[w]))
            res = s - (p * i_seen + b)
            thr = max(3 * 1.4826 * float(np.median(np.abs(res[w]))), 0.01)
            w = valid & (np.abs(res) <= thr)
        return min(max(-b / p, ic_lo), ic_hi), p

    def make(first, th) -> StripModel:
        return StripModel(wall_a, wall_b, float(th[0]), float(th[1]), float(th[2]), first)

    def refine(first, th, use):
        """Levenberg-Marquardt on (z, i_corner, pitch) over the LEDs idx[use]."""
        free = [0, 1] if pitch is not None else [0, 1, 2]
        step = np.array([1e-4, 1e-3, 1e-6])
        lo = np.array([z_lo, ic_lo, p_lo])
        hi = np.array([z_hi, ic_hi, p_hi])

        def resid(x):
            r = (predict(make(first, x))[use] - uv_obs[use]).ravel()
            return np.where(np.isnan(r), _BIG_PX, r)

        th = np.array(th, float)
        r = resid(th)
        cost, lam = float(r @ r), 1e-3
        for _ in range(60):
            J = np.empty((len(r), len(free)))
            for k, j in enumerate(free):
                d = np.zeros(3)
                d[j] = step[j]
                J[:, k] = (resid(th + d) - r) / step[j]
            H, g = J.T @ J, J.T @ r
            try:
                dx = np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * np.eye(len(free)), -g)
            except np.linalg.LinAlgError:
                break
            new = th.copy()
            new[free] += dx
            new = np.clip(new, lo, hi)
            rn = resid(new)
            cn = float(rn @ rn)
            if cn < cost:
                done = cost - cn < 1e-12 * max(cost, 1e-12)
                th, r, cost, lam = new, rn, cn, max(lam / 3, 1e-9)
                if done:
                    break
            else:
                lam *= 5
                if lam > 1e8:
                    break
        return th

    def inliers_of(e: np.ndarray) -> np.ndarray:
        return e <= max(5.0, 3.0 * float(np.median(e)))

    zs = np.linspace(z_lo, z_hi, max(2, math.ceil((z_hi - z_lo) / _Z_STEP) + 1))
    if z_hi - z_lo < 1e-9:
        zs = np.array([z_lo])
    best = None
    for first in ("a", "b"):
        coarse = []
        for z in zs:
            s0 = start(first, float(z))
            if s0 is None:
                continue
            th = np.array([z, s0[0], s0[1]])
            e = errors(make(first, th))
            coarse.append((float(np.median(e)), th))
        coarse.sort(key=lambda c: c[0])
        for _, th in coarse[:_KEEP_PER_FIRST]:
            e = errors(make(first, th))
            use = inliers_of(e)
            th = refine(first, th, use)
            e = errors(make(first, th))
            use = inliers_of(e)  # the second pass, once
            th = refine(first, th, use)
            e = errors(make(first, th))
            use = inliers_of(e)
            score = float(np.sum(np.minimum(e, _CAP_PX) ** 2))
            if best is None or score < best[0]:
                best = (score, first, th, e, use)
    if best is None:
        raise ValueError("no strip placement is consistent with the walls and the camera")
    _, first, th, e, use = best
    inl = np.zeros(count, bool)
    inl[idx[use]] = True
    rms = float(np.sqrt(np.mean(e[use] ** 2))) if use.any() else float("inf")
    return StripFit(make(first, th), rms, n_leds_seen, int(inl.sum()), inl)
