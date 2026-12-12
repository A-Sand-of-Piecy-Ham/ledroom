"""From per-array bearings to a room position, and smoothing over time. Stubs for M5."""

from __future__ import annotations

import numpy as np


def world_bearing(theta_deg: float, facing_deg: float) -> float:
    """Room-frame bearing of an array-frame theta: facing - theta, wrapped to (-180, 180].

    Inverse of sim.bearing_from (docs/DESIGN.md, "Frames").
    """
    raise NotImplementedError("M5: world_bearing")


def intersect(positions, bearings_deg, min_angle_deg: float = 15.0) -> np.ndarray | None:
    """Least-squares point closest to every bearing ray.

    positions: (A, 2) array centres; bearings_deg: (A,) room-frame bearings.
    Minimises the sum of squared perpendicular distances to the lines. Returns
    (2,) or None when: fewer than 2 rays; no pair of rays differs by at least
    min_angle_deg (as lines, so 10 and 190 degrees are parallel); or the point
    lies behind any array (its offset from that array has a negative dot
    product with the ray's direction).
    """
    raise NotImplementedError("M5: intersect")


class Tracker:
    """Smooths positions and holds the last one briefly through gaps.

    update(xy, t): the first fix is taken as is; later fixes move the estimate
    by alpha * (xy - estimate). With xy None, returns the estimate while
    t - last_fix_time <= hold_s, then None, and the next fix starts afresh.
    """

    def __init__(self, alpha: float = 0.4, hold_s: float = 1.5):
        raise NotImplementedError("M5: Tracker.__init__")

    def update(self, xy, t: float) -> np.ndarray | None:
        raise NotImplementedError("M5: Tracker.update")
