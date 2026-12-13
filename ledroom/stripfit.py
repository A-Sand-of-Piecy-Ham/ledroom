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

from dataclasses import dataclass

import numpy as np

from .camcal import Marker

MIN_SEEN = 10  # fewer seen LEDs than this: fit_strip refuses


@dataclass(frozen=True)
class Wall:
    """A vertical wall plane."""

    point: tuple[float, float, float]  # any point on the plane, room frame, metres
    inward: tuple[float, float, float]  # unit horizontal normal pointing into the room


@dataclass(frozen=True)
class StripModel:
    wall_a: Wall
    wall_b: Wall
    z: float
    i_corner: float
    pitch: float
    first: str  # "a" or "b"


@dataclass(frozen=True)
class StripFit:
    model: StripModel
    rms_px: float  # RMS reprojection error over the inliers
    n_seen: int  # LEDs with a centroid (non-NaN rows of uv)
    n_used: int  # inliers among them
    inliers: np.ndarray  # (count,) bool; False for unseen LEDs and for outliers


def wall_from_marker(marker: Marker) -> Wall:
    """The wall a wall marker is on: through marker.center, inward = (cos yaw, sin yaw, 0).

    Raises ValueError when marker.kind is not "wall".
    """
    raise NotImplementedError("M17")


def corner(wall_a: Wall, wall_b: Wall, z: float) -> np.ndarray:
    """(3,) the point on both walls at height z.

    Raises ValueError when the walls are parallel (|inward_a x inward_b| < 1e-6).
    """
    raise NotImplementedError("M17")


def along(wall: Wall, other: Wall) -> np.ndarray:
    """(3,) unit horizontal direction in ``wall`` pointing away from ``other``.

    Perpendicular to wall.inward, z component 0, and dot(result, other.inward) > 0.
    Raises ValueError when the walls are parallel.
    """
    raise NotImplementedError("M17")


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
    raise NotImplementedError("M17")


def strip_path(model: StripModel, count: int) -> list[list[float]]:
    """The room.toml ``leds.path`` polyline for ``model``: [[x, y], ...].

    [LED 0, corner, LED count-1] in the floor plane, or [LED 0, LED count-1]
    when i_corner <= 0 or >= count - 1 (all on one wall).
    Invariant: leds.led_positions(strip_path(m, n), n) == strip_points(m, n)[:, :2].
    """
    raise NotImplementedError("M17")


def project(
    points: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray, dist: np.ndarray | None
) -> np.ndarray:
    """(N, 2) pixels of room points (N, 3), like cv2.projectPoints; NaN rows behind the camera.

    dist None or empty means no distortion; 4 or 5 coefficients (k1, k2, p1, p2[, k3]).
    """
    raise NotImplementedError("M17")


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
    raise NotImplementedError("M17")
