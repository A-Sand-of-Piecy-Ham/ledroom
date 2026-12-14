"""Camera self-calibration from ArUco markers, and a floor-plan coverage score.

Room frame as everywhere else: metres, x/y on the floor, z up, angles in degrees
counter-clockwise from +x. Camera frame is OpenCV's: x right, y down, z forward.

Pieces (plain functions over numpy arrays; cv2 is imported inside the functions
that need it, so importing this module needs only numpy):

* intrinsics: ChArUco board views -> camera matrix K, distortion, RMS error
  (``calibrate_intrinsics``), stored at ``config/cameras/<name>.json``;
* room markers: ``config/markers.toml`` (see ``config/markers.example.toml``)
  -> corner world points (``marker_corners_world``);
* pose: marker detections + K -> camera position, yaw, pitch in the room frame
  (``solve_pose``), stored at ``config/cameras/<name>_pose.json``;
* coverage: how well two cameras together localise a floor point
  (``coverage_quality``), drawn by ``scripts/camera-coverage``.

Command line: ``python3 -m ledroom.camcal intrinsics|pose --name N --device D``.
Live capture needs a camera; ``--image file.png`` is the offline alternative.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

ROOM_DICT = "DICT_4X4_50"  # room markers (ids 0-9 are printed by scripts/aruco-print)
BOARD_DICT = "DICT_5X5_50"  # ChArUco board: a different dictionary, so ids never clash
BOARD_SQUARES = (7, 5)  # squares across, down
BOARD_SQUARE_M = 0.030
BOARD_MARKER_M = 0.022

MIN_BOARD_CORNERS = 8  # a view must show at least this many ChArUco corners
MIN_VIEW_SHIFT_PX = 25.0  # a new view's corners must differ this much from every kept view
TARGET_VIEWS = 25  # `intrinsics` stops after this many kept views
POSE_PERIOD_S = 0.5  # `pose` live loop: about 2 Hz


# --- room markers -------------------------------------------------------------------


@dataclass(frozen=True)
class Marker:
    """One printed marker fixed in the room.

    ``kind`` is "wall" (vertical), "floor" (lying face up) or "ceiling" (face down).
    For a wall marker ``yaw_deg`` is the direction its face points (its normal, in the
    floor plane); for a floor or ceiling marker it is the direction of the marker's top
    edge. ``roll_deg`` turns the marker about its normal, counter-clockwise as seen by
    someone looking at the face (0 = upright wall marker; the survey solves it).
    """

    id: int
    center: tuple[float, float, float]
    kind: str
    yaw_deg: float
    roll_deg: float = 0.0
    size_m: float | None = None  # this marker's own side; None = the file's default size_m


def marker_axes(marker: Marker) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(right, up, normal) world unit vectors, as seen by someone looking at the face."""
    yaw = math.radians(marker.yaw_deg)
    if marker.kind == "wall":
        normal = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
    elif marker.kind in ("floor", "ceiling"):
        normal = np.array([0.0, 0.0, 1.0 if marker.kind == "floor" else -1.0])
        up = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    else:
        raise ValueError(
            f"marker {marker.id}: kind must be 'wall', 'floor' or 'ceiling', got {marker.kind!r}"
        )
    right = np.cross(-normal, up)  # viewer looks along -normal
    if marker.roll_deg:
        c, s = math.cos(math.radians(marker.roll_deg)), math.sin(math.radians(marker.roll_deg))
        up, right = up * c + np.cross(normal, up) * s, right * c + np.cross(normal, right) * s
    return right, up, normal


def marker_corners_world(marker: Marker, size_m: float) -> np.ndarray:
    """(4, 3) corners in OpenCV's order: top-left, top-right, bottom-right, bottom-left."""
    right, up, _ = marker_axes(marker)
    c = np.asarray(marker.center, dtype=float)
    h = (marker.size_m or size_m) / 2.0  # a printed marker's measured side beats the default
    return np.array(
        [
            c - right * h + up * h,
            c + right * h + up * h,
            c + right * h - up * h,
            c - right * h - up * h,
        ]
    )


def load_markers(path: Path | str) -> tuple[float, dict[int, Marker]]:
    """Read markers.toml -> (marker side in metres, markers by id)."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    markers: dict[int, Marker] = {}
    for m in data.get("marker", []):
        mk = Marker(
            int(m["id"]),
            tuple(float(v) for v in m["center"]),
            m["kind"],
            float(m.get("yaw_deg", 0.0)),
            float(m.get("roll_deg", 0.0)),
            float(m["size_m"]) if "size_m" in m else None,
        )
        marker_axes(mk)  # validates kind
        markers[mk.id] = mk
    return float(data["size_m"]), markers


# --- intrinsics ---------------------------------------------------------------------


@dataclass(frozen=True)
class Intrinsics:
    """One camera's lens model: pinhole matrix K, distortion, and the fit's RMS error."""

    K: np.ndarray  # 3x3
    dist: np.ndarray  # distortion coefficients, 1-D
    rms: float  # RMS reprojection error of the calibration, px
    size: tuple[int, int]  # image (width, height)

    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.size[0] / (2.0 * float(self.K[0, 0]))))


def make_board():
    """The printed ChArUco board (``scripts/aruco-print`` draws the same one)."""
    import cv2

    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, BOARD_DICT))
    return cv2.aruco.CharucoBoard(BOARD_SQUARES, BOARD_SQUARE_M, BOARD_MARKER_M, dic)


def detect_charuco(image: np.ndarray, board) -> tuple[np.ndarray | None, np.ndarray | None]:
    """ChArUco corners (N,1,2) and ids (N,1) seen in ``image``, or (None, None)."""
    import cv2

    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(image)
    if corners is None or ids is None or len(ids) == 0:
        return None, None
    return corners, ids


def calibrate_intrinsics(
    views, board, size: tuple[int, int], *, free_k3: bool = False
) -> Intrinsics:
    """Camera matrix and distortion from ``views``, a list of (corners, ids) pairs.

    The radial term k3 is held at 0 unless ``free_k3``: with a small board and few tilted views
    it is unconstrained and soaks up error (real PS3 Eye fit: k3 = -12, fx = 982 for a 75 deg lens).
    """
    import cv2

    obj, img = [], []
    for corners, ids in views:
        o, i = board.matchImagePoints(corners, ids)
        obj.append(o)
        img.append(i)
    flags = 0 if free_k3 else cv2.CALIB_FIX_K3
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
    return Intrinsics(K, dist.ravel(), float(rms), (int(size[0]), int(size[1])))


TILT_MIN_DEG = (
    20.0  # a view counts as tilted when the board normal is this far off the optical axis
)
TILTED_VIEWS_NEEDED = 3
EDGE_FRAC = 0.2  # kept corners must reach within this fraction of each image edge


def view_tilt_deg(corners, ids, board, size: tuple[int, int]) -> float | None:
    """Angle between the board's normal and the optical axis, from a rough pinhole (f = width).

    Rough on purpose: the real intrinsics are what is being solved for; 20 deg of tilt is
    far larger than the error of this guess. None when the pose cannot be solved.
    """
    import cv2

    o, i = board.matchImagePoints(corners, ids)
    K = np.array([[size[0], 0, size[0] / 2], [0, size[0], size[1] / 2], [0, 0, 1.0]])
    ok, rvec, _ = cv2.solvePnP(o, i, K, None)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return math.degrees(math.acos(min(1.0, abs(float(R[2, 2])))))


def coverage_gaps(views, board, size: tuple[int, int]) -> list[str]:
    """What the kept views still lack for a trustworthy fit; empty when they suffice."""
    w, h = size
    pts = (
        np.concatenate([np.asarray(c, float).reshape(-1, 2) for c, _ in views])
        if views
        else np.empty((0, 2))
    )
    gaps = []
    if len(pts) == 0 or pts[:, 0].min() > EDGE_FRAC * w:
        gaps.append("left edge")
    if len(pts) == 0 or pts[:, 0].max() < (1 - EDGE_FRAC) * w:
        gaps.append("right edge")
    if len(pts) == 0 or pts[:, 1].min() > EDGE_FRAC * h:
        gaps.append("top edge")
    if len(pts) == 0 or pts[:, 1].max() < (1 - EDGE_FRAC) * h:
        gaps.append("bottom edge")
    for name, sel in (
        ("top-left", lambda p: (p[:, 0] < w / 2) & (p[:, 1] < h / 2)),
        ("top-right", lambda p: (p[:, 0] >= w / 2) & (p[:, 1] < h / 2)),
        ("bottom-left", lambda p: (p[:, 0] < w / 2) & (p[:, 1] >= h / 2)),
        ("bottom-right", lambda p: (p[:, 0] >= w / 2) & (p[:, 1] >= h / 2)),
    ):
        if len(pts) == 0 or not sel(pts).any():
            gaps.append(f"{name} quadrant")
    tilts = [view_tilt_deg(c, i, board, size) for c, i in views]
    n_tilted = sum(t is not None and t > TILT_MIN_DEG for t in tilts)
    if n_tilted < TILTED_VIEWS_NEEDED:
        gaps.append(
            f"tilted views {n_tilted}/{TILTED_VIEWS_NEEDED} "
            f"(tilt the board over {TILT_MIN_DEG:.0f} deg)"
        )
    return gaps


def save_intrinsics(path: Path | str, name: str, intr: Intrinsics) -> None:
    """Write `intr` to a JSON file under the camera's `name`."""
    _write_json(
        path,
        {
            "name": name,
            "image_size": list(intr.size),
            "K": intr.K.tolist(),
            "dist": intr.dist.tolist(),
            "rms_px": intr.rms,
            "hfov_deg": round(intr.hfov_deg(), 2),
        },
    )


def load_intrinsics(path: Path | str) -> Intrinsics:
    """Read the file `save_intrinsics` wrote."""
    d = json.loads(Path(path).read_text())
    return Intrinsics(
        np.array(d["K"], dtype=float),
        np.array(d["dist"], dtype=float),
        float(d["rms_px"]),
        (int(d["image_size"][0]), int(d["image_size"][1])),
    )


# --- pose ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pose:
    """A camera's place in the room frame: position, yaw, pitch (and the OpenCV rvec/tvec)."""

    position: tuple[float, float, float]  # camera centre, room frame, metres
    yaw_deg: float  # optical axis direction in the floor plane, CCW from +x
    pitch_deg: float  # optical axis elevation, positive up
    reproj_px: float  # mean reprojection error over all corners used
    marker_ids: tuple[int, ...]
    rvec: tuple[float, float, float] | None = None  # OpenCV room->camera rotation vector
    tvec: tuple[float, float, float] | None = None  # OpenCV room->camera translation

    def mic_array(self, offset: ArrayOffset | None = None) -> tuple[tuple[float, float], float]:
        """(position, facing_deg) to put in room.toml: the optical axis is broadside.

        With ``offset`` the array centre is the camera centre plus the offset (given in camera
        axes) rotated into the room, and the facing gets the offset's yaw added.
        """
        if offset is None:
            return (round(self.position[0], 3), round(self.position[1], 3)), round(self.yaw_deg, 1)
        R = camera_rotation(self.yaw_deg, self.pitch_deg)
        pos = np.asarray(self.position) + R.T @ np.array([offset.x, offset.y, offset.z])
        return (round(float(pos[0]), 3), round(float(pos[1]), 3)), round(
            self.yaw_deg + offset.yaw_deg, 1
        )


@dataclass(frozen=True)
class ArrayOffset:
    """Mic-array centre in camera axes (x right, y down, z forward; metres) and its yaw."""

    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw_deg: float = 0.0  # array broadside direction minus the optical axis, CCW
    verified: bool = False  # measured on this rig, not a catalogue guess
    note: str = ""


# Starting values by camera name (config/cameras/<name>.json); unverified until measured.
DEFAULT_ARRAY_OFFSETS = {
    "kinect": ArrayOffset(
        0.0,
        0.03,
        0.0,
        note="unverified: the Kinect v1's microphone bar sits under the lens; 3 cm is a guess",
    ),
    "eye": ArrayOffset(note="unverified: measure with the ruler (array centre to lens centre)"),
}


def load_array_offset(config_dir: Path | str, name: str) -> ArrayOffset:
    """``<config>/cameras/<name>_array_offset.toml`` (keys x, y, z, yaw_deg, note), else the
    default for the camera name, else zero. A file counts as verified."""
    path = Path(config_dir) / "cameras" / f"{name}_array_offset.toml"
    if path.exists():
        with open(path, "rb") as f:
            d = tomllib.load(f)
        return ArrayOffset(
            float(d.get("x", 0.0)),
            float(d.get("y", 0.0)),
            float(d.get("z", 0.0)),
            float(d.get("yaw_deg", 0.0)),
            True,
            str(d.get("note", "")),
        )
    return DEFAULT_ARRAY_OFFSETS.get(name, ArrayOffset(note="no offset configured"))


def camera_rotation(yaw_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """World-to-camera rotation for a camera with zero roll looking along (yaw, pitch)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)])
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    return np.array([right, down, f])


def detect_room_markers(image: np.ndarray) -> dict[int, np.ndarray]:
    """Markers of ``ROOM_DICT`` seen in ``image``: id -> (4, 2) pixel corners."""
    import cv2

    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ROOM_DICT))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # pose needs sub-pixel corners
    corners, ids, _ = cv2.aruco.ArucoDetector(dic, params).detectMarkers(image)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners, strict=True)}


MIN_SIDE_PX = 20.0  # a marker whose shortest side is under this has corners good to no better
MAX_VIEW_ANGLE_DEG = 70.0  # beyond this the marker is seen nearly edge-on and its pose flips


def view_angle_deg(corners: np.ndarray, K: np.ndarray, dist: np.ndarray) -> float | None:
    """Angle between a marker's plane normal and the ray to its centre (0 = face on)."""
    import cv2

    ok, rvec, tvec = cv2.solvePnP(
        LOCAL_UNIT_SQUARE,
        np.asarray(corners, np.float64).reshape(4, 2),
        K,
        dist,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        return None
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    ray = tvec.reshape(3) / np.linalg.norm(tvec)
    return math.degrees(math.acos(min(1.0, abs(float(normal @ ray)))))


LOCAL_UNIT_SQUARE = np.array([[-0.5, 0.5, 0], [0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 0]])


def screen_detections(
    detections: dict[int, np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
    *,
    min_side_px: float = MIN_SIDE_PX,
    max_angle_deg: float = MAX_VIEW_ANGLE_DEG,
) -> tuple[dict[int, np.ndarray], dict[int, str]]:
    """Keep the detections fit for surveying: (kept, {id: reason it was rejected}).

    Rejects a quad that is not convex (a mis-detected or folded corner order), one whose
    shortest side is under ``min_side_px``, and one seen more than ``max_angle_deg`` from face
    on, where the corner noise turns into a large pose error and IPPE's two solutions merge.
    """
    kept: dict[int, np.ndarray] = {}
    why: dict[int, str] = {}
    for i, c in detections.items():
        q = np.asarray(c, float).reshape(4, 2)
        edges = np.roll(q, -1, axis=0) - q
        cross = (
            edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1]
            - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
        )
        if not (np.all(cross > 0) or np.all(cross < 0)):
            why[i] = "quad not convex"
            continue
        side = float(np.linalg.norm(edges, axis=1).min())
        if side < min_side_px:
            why[i] = f"side {side:.0f} px under {min_side_px:.0f}"
            continue
        ang = view_angle_deg(q, K, dist)
        if ang is None or ang > max_angle_deg:
            why[i] = "no pose" if ang is None else f"seen {ang:.0f} deg off face-on"
            continue
        kept[i] = c
    return kept, why


def _pose_from_rt(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, float, float]:
    pos = -R.T @ t.reshape(3)
    axis = R.T @ np.array([0.0, 0.0, 1.0])
    return pos, math.degrees(math.atan2(axis[1], axis[0])), math.degrees(math.asin(axis[2]))


def solve_pose(
    detections: dict[int, np.ndarray],
    markers: dict[int, Marker],
    size_m: float,
    K: np.ndarray,
    dist: np.ndarray,
) -> Pose:
    """Camera pose in the room frame from every detected marker that is in ``markers``.

    One marker: IPPE_SQUARE in the marker's own frame, moved to the room frame.
    Several: SQPNP over all their corners jointly, then Levenberg-Marquardt refinement.
    Raises ValueError when no detected id is known.
    """
    import cv2

    ids = sorted(i for i in detections if i in markers)
    if not ids:
        raise ValueError("no detected marker is listed in markers.toml")
    world = np.concatenate([marker_corners_world(markers[i], size_m) for i in ids])
    pix = np.concatenate([np.asarray(detections[i], dtype=np.float64).reshape(4, 2) for i in ids])
    if len(ids) == 1:
        h = (markers[ids[0]].size_m or size_m) / 2.0
        local = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(local, pix, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            raise ValueError("solvePnP failed")
        R_m, _ = cv2.Rodrigues(rvec)
        right, up, normal = marker_axes(markers[ids[0]])
        Rw = np.column_stack([right, up, normal])  # marker frame -> room frame
        R = R_m @ Rw.T
        t = tvec.reshape(3) - R @ np.asarray(markers[ids[0]].center)
    else:
        ok, rvec, tvec = cv2.solvePnP(world, pix, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError("solvePnP failed")
        rvec, tvec = cv2.solvePnPRefineLM(world, pix, K, dist, rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.reshape(3)
    proj, _ = cv2.projectPoints(world, cv2.Rodrigues(R)[0], t, K, dist)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - pix, axis=1).mean())
    pos, yaw, pitch = _pose_from_rt(R, t)
    rv = cv2.Rodrigues(R)[0].reshape(3)
    return Pose(
        (float(pos[0]), float(pos[1]), float(pos[2])),
        yaw,
        pitch,
        err,
        tuple(ids),
        tuple(float(v) for v in rv),
        tuple(float(v) for v in np.asarray(t).reshape(3)),
    )


def save_pose(path: Path | str, name: str, pose: Pose) -> None:
    """Write `pose` to JSON, with the mic-array position and facing derived from it."""
    mic_pos, facing = pose.mic_array()
    doc = {
        "name": name,
        "position": list(pose.position),
        "yaw_deg": pose.yaw_deg,
        "pitch_deg": pose.pitch_deg,
        "reproj_px": pose.reproj_px,
        "marker_ids": list(pose.marker_ids),
        "room_toml": {"position": list(mic_pos), "facing_deg": facing},
    }
    if pose.rvec is not None and pose.tvec is not None:
        doc["rvec"], doc["tvec"] = list(pose.rvec), list(pose.tvec)
    _write_json(path, doc)


def load_pose(path: Path | str) -> Pose:
    """Read the file `save_pose` wrote."""
    d = json.loads(Path(path).read_text())
    return Pose(
        tuple(d["position"]),
        float(d["yaw_deg"]),
        float(d["pitch_deg"]),
        float(d["reproj_px"]),
        tuple(d["marker_ids"]),
        tuple(float(v) for v in d["rvec"]) if "rvec" in d else None,
        tuple(float(v) for v in d["tvec"]) if "tvec" in d else None,
    )


def _write_json(path: Path | str, data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n")


# --- coverage -----------------------------------------------------------------------


@dataclass(frozen=True)
class CamView:
    """A camera reduced to the floor plan: where it is, where it looks, how wide."""

    name: str
    x: float
    y: float
    yaw_deg: float
    hfov_deg: float


def in_view(cam: CamView, pts: np.ndarray) -> np.ndarray:
    """Which of ``pts`` (N, 2) lie inside the camera's horizontal field of view."""
    d = np.asarray(pts, dtype=float) - [cam.x, cam.y]
    bearing = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    off = (bearing - cam.yaw_deg + 180.0) % 360.0 - 180.0
    return np.abs(off) <= cam.hfov_deg / 2.0


def coverage_quality(cams: list[CamView], pts: np.ndarray) -> np.ndarray:
    """Localisation quality of floor points (N, 2): 0 to 1.

    For each pair of cameras that both see a point, the sine of the angle between
    the two viewing rays (1 = perpendicular, best; 0 = parallel, or fewer than two
    cameras see the point); the best pair counts.
    """
    pts = np.asarray(pts, dtype=float)
    vis = [in_view(c, pts) for c in cams]
    rays = []
    for c in cams:
        d = pts - [c.x, c.y]
        rays.append(d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9))
    q = np.zeros(len(pts))
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            s = np.abs(rays[i][:, 0] * rays[j][:, 1] - rays[i][:, 1] * rays[j][:, 0])
            q = np.maximum(q, np.where(vis[i] & vis[j], s, 0.0))
    return q


def load_camera_view(name: str, config_dir: Path | str = CONFIG_DIR) -> CamView:
    """Pose and intrinsics JSON of camera ``name`` -> its floor-plan view."""
    cams = Path(config_dir) / "cameras"
    pose = load_pose(cams / f"{name}_pose.json")
    intr = load_intrinsics(cams / f"{name}.json")
    return CamView(name, pose.position[0], pose.position[1], pose.yaw_deg, intr.hfov_deg())


# --- command line -------------------------------------------------------------------


def _open_capture(device: str, size: tuple[int, int] = (640, 480)):
    import cv2

    cap = cv2.VideoCapture(int(device) if device.isdigit() else device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {device}")
    for _ in range(5):  # let exposure settle
        cap.read()
    return cap


def _frames(args):
    """Yield frames from --image files, or from the camera until interrupted."""
    import cv2

    if args.image:
        for p in args.image:
            img = cv2.imread(p)
            if img is None:
                raise SystemExit(f"cannot read image {p}")
            yield img
        return
    if not args.device:
        raise SystemExit("give --device /dev/videoN or --image FILE")
    cap = _open_capture(args.device)
    try:
        while True:
            ok, frame = cap.read()
            if ok:
                yield frame
    finally:
        cap.release()


def _cmd_intrinsics(args) -> int:
    board = make_board()
    views, size = [], None
    try:
        for frame in _frames(args):
            size = (frame.shape[1], frame.shape[0])
            corners, ids = detect_charuco(frame, board)
            if corners is None or len(ids) < MIN_BOARD_CORNERS:
                continue
            pts = {int(i): c.reshape(2) for i, c in zip(ids.ravel(), corners, strict=True)}
            if any(_view_shift(pts, v) < MIN_VIEW_SHIFT_PX for v in kept_points(views)):
                continue
            views.append((corners, ids))
            gaps = coverage_gaps(views, board, size)
            print(
                f"kept view {len(views)} ({len(ids)} corners); still missing: "
                f"{', '.join(gaps) if gaps else 'nothing'}",
                flush=True,
            )
            if len(views) >= args.views and not gaps:
                break  # enough views, and they cover the image
    except KeyboardInterrupt:
        print("stopped; solving with the views kept")
    if len(views) < 3 and not args.image:
        raise SystemExit(f"only {len(views)} usable views; show the board at more angles")
    if not views:
        raise SystemExit("board not found in any image")
    intr = calibrate_intrinsics(views, board, size, free_k3=args.free_k3)
    hfov = intr.hfov_deg()
    print(f"rms {intr.rms:.3f} px, hfov {hfov:.1f} deg, k = {np.round(intr.dist, 3).tolist()}")
    problems = [
        f"views do not cover the image: {', '.join(g)}"
        for g in [coverage_gaps(views, board, size)]
        if g
    ]
    if args.expect_hfov and not args.expect_hfov[0] <= hfov <= args.expect_hfov[1]:
        problems.append(
            f"hfov {hfov:.1f} deg is outside the expected {args.expect_hfov[0]:g}-"
            f"{args.expect_hfov[1]:g} deg"
        )
    if problems and not args.force:
        for p in problems:
            print(f"refusing to save: {p}")
        print("nothing written (--force saves anyway)")
        return 1
    path = Path(args.config) / "cameras" / f"{args.name}.json"
    save_intrinsics(path, args.name, intr)
    print(f"wrote {path}" + (" (forced despite the problems above)" if problems else ""))
    return 0


def kept_points(views) -> list[dict[int, np.ndarray]]:
    """Per view, a {marker id: its 4 corner pixels} map from detector (corners, ids) output."""
    return [
        {int(i): c.reshape(2) for i, c in zip(ids.ravel(), corners, strict=True)}
        for corners, ids in views
    ]


def _view_shift(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> float:
    """Mean pixel distance between the corners two views share (inf if none)."""
    common = a.keys() & b.keys()
    if not common:
        return math.inf
    return float(np.mean([np.linalg.norm(a[i] - b[i]) for i in common]))


def _cmd_pose(args) -> int:
    size_m, markers = load_markers(args.markers)
    intr = load_intrinsics(Path(args.config) / "cameras" / f"{args.name}.json")
    out = Path(args.config) / "cameras" / f"{args.name}_pose.json"
    last = None
    try:
        for frame in _frames(args):
            det = detect_room_markers(frame)
            try:
                pose = solve_pose(det, markers, size_m, intr.K, intr.dist)
            except ValueError as e:
                print(f"no pose: {e} (seen ids {sorted(det)})", flush=True)
            else:
                last = pose
                mic_pos, facing = pose.mic_array()
                print(
                    f"pos ({pose.position[0]:.3f}, {pose.position[1]:.3f}, "
                    f"{pose.position[2]:.3f}) m  yaw {pose.yaw_deg:.1f}  pitch "
                    f"{pose.pitch_deg:.1f}  reproj {pose.reproj_px:.2f} px  ids "
                    f"{list(pose.marker_ids)}  -> room.toml position = {list(mic_pos)}, "
                    f"facing_deg = {facing}",
                    flush=True,
                )
                if args.once or args.image:
                    break
            if args.once or args.image:
                continue
            time.sleep(POSE_PERIOD_S)
    except KeyboardInterrupt:
        pass
    if last is None:
        raise SystemExit("no pose found; nothing written")
    save_pose(out, args.name, last)
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point of `python3 -m ledroom.camcal`; returns the process exit code."""
    ap = argparse.ArgumentParser(
        prog="python3 -m ledroom.camcal", description=__doc__.split("\n")[0]
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("intrinsics", _cmd_intrinsics), ("pose", _cmd_pose)):
        p = sub.add_parser(name)
        p.add_argument("--name", required=True, help="camera name, e.g. kinect or eye")
        p.add_argument("--device", help="/dev/videoN or N")
        p.add_argument("--image", nargs="+", help="image file(s) instead of a camera")
        p.add_argument("--config", default=str(CONFIG_DIR), help="config directory")
        p.set_defaults(fn=fn)
        if name == "intrinsics":
            p.add_argument("--views", type=int, default=TARGET_VIEWS)
            p.add_argument(
                "--free-k3", action="store_true", help="fit k3 too (default: fixed at 0)"
            )
            p.add_argument(
                "--expect-hfov", nargs=2, type=float, metavar=("LO", "HI"),
                help="refuse to save when the fitted horizontal FOV is outside LO..HI degrees "
                "(PS3 Eye: 50 80; Kinect RGB: 50 65)",
            )  # fmt: skip
            p.add_argument("--force", action="store_true", help="save despite failed checks")
        else:
            p.add_argument("--once", action="store_true", help="one pose, write, exit")
            p.add_argument("--markers", default=str(CONFIG_DIR / "markers.toml"))
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
