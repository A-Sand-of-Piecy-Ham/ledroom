"""From per-array bearings to a room position, and smoothing over time. Stubs for M5."""

from __future__ import annotations

import numpy as np


def world_bearing(theta_deg: float, facing_deg: float) -> float:
    """Room-frame bearing of an array-frame theta: facing - theta, wrapped to (-180, 180].

    Inverse of sim.bearing_from (docs/DESIGN.md, "Frames").
    """
    world = facing_deg - theta_deg
    return 180.0 - (180.0 - world) % 360.0  # (-180, 180], as in sim.bearing_from


def intersect(positions, bearings_deg, min_angle_deg: float = 15.0) -> np.ndarray | None:
    """Least-squares point closest to every bearing ray.

    positions: (A, 2) array centres; bearings_deg: (A,) room-frame bearings.
    Minimises the sum of squared perpendicular distances to the lines. Returns
    (2,) or None when: fewer than 2 rays; no pair of rays differs by at least
    min_angle_deg (as lines, so 10 and 190 degrees are parallel); or the point
    lies behind any array (its offset from that array has a negative dot
    product with the ray's direction).
    """
    p = np.asarray(positions, dtype=float).reshape(-1, 2)
    b = np.asarray(bearings_deg, dtype=float).reshape(-1)
    if p.shape[0] != b.shape[0]:
        raise ValueError("positions and bearings_deg differ in length")
    n = b.shape[0]
    if n < 2:
        return None

    # Angle between two rays as lines: 10 and 190 degrees give 0.
    diff = np.abs(b[:, None] - b[None, :]) % 180.0
    line_gap = np.minimum(diff, 180.0 - diff)
    i, j = np.triu_indices(n, 1)
    if not np.any(line_gap[i, j] >= min_angle_deg):
        return None

    # Each ray n_i . (x - p_i) = 0 with unit normal n_i; minimise sum (n_i . (x - p_i))^2.
    theta = np.radians(b)
    normals = np.column_stack([-np.sin(theta), np.cos(theta)])
    m = normals.T @ normals
    if abs(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) < 1e-12:
        return None  # all rays parallel, so no unique point
    rhs = normals.T @ np.sum(normals * p, axis=1)
    x = np.linalg.solve(m, rhs)

    # Reject a point behind any array: its offset must point along that array's ray.
    dirs = np.column_stack([np.cos(theta), np.sin(theta)])
    if np.any(np.sum((x - p) * dirs, axis=1) < 0.0):
        return None
    return x


class Tracker:
    """Smooths positions and holds the last one briefly through gaps.

    update(xy, t): the first fix is taken as is; later fixes move the estimate
    by alpha * (xy - estimate). With xy None, returns the estimate while
    t - last_fix_time <= hold_s, then None, and the next fix starts afresh.
    """

    def __init__(self, alpha: float = 0.4, hold_s: float = 1.5):
        self.alpha = alpha
        self.hold_s = hold_s
        self._est: np.ndarray | None = None
        self._last_fix_t: float | None = None

    def update(self, xy, t: float) -> np.ndarray | None:
        if self._est is not None and t - self._last_fix_t > self.hold_s:
            self._est = None  # target lost: the next fix starts afresh
        if xy is None:
            return None if self._est is None else self._est.copy()
        fix = np.asarray(xy, dtype=float)
        if self._est is None:
            self._est = fix.copy()
        else:
            self._est = self._est + self.alpha * (fix - self._est)
        self._last_fix_t = t
        return self._est.copy()
