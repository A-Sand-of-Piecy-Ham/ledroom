"""Camera calibration of LED positions (M11).

The PS3 Eye watches the strip while its LEDs light one at a time. Each LED's
image position, found against a dark reference frame, gives a track through
the image. The track's sharpest turns are the strip's corners, which match the
interior points of `leds.path`. LEDs between two corners are spaced evenly in
the room, so slack or uneven hanging at one corner no longer shifts every LED
after it. The result, (count, 2) room metres, goes to a JSON map that App uses
in place of `leds.led_positions` when `leds.map` is set.

Only `run_calibration` touches hardware (the camera, the strip). It imports
cv2 at call time, like sounddevice in capture.py, so tests and the service run
without OpenCV. Everything else is plain numpy.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

# The PS3 Eye by its stable udev name: the /dev/videoN number moves when another
# camera (the Kinect's RGB node) appears or not at boot; it was video9, then video8.
EYE_DEVICE = "/dev/v4l/by-id/usb-OmniVision_Technologies__Inc._USB_Camera-B4.09.24.1-video-index0"

# v4l2-ctl controls, in order: the manual switches must be set before exposure
# and gain, which the driver marks inactive while the automatic modes are on.
# Low exposure and gain keep a lit LED a small spot, not a bloom.
_CAMERA_CONTROLS = (
    "auto_exposure=1",
    "gain_automatic=0",
    "white_balance_automatic=0",
    "exposure=30",
    "gain=8",
)
_FLUSH_GRABS = 5  # frames dequeued before the one kept (V4L2 queues up to 4)


def _fill_track(uv: np.ndarray) -> np.ndarray:
    """uv with NaN rows filled by linear interpolation over the index (ends: nearest seen)."""
    uv = np.asarray(uv, dtype=float)
    seen = ~np.isnan(uv).any(axis=1)
    if seen.sum() < 2:
        raise ValueError("need at least 2 seen LEDs to find corners")
    idx = np.arange(len(uv))
    return np.stack([np.interp(idx, idx[seen], uv[seen, k]) for k in range(2)], axis=1)


def led_centroid(on, off, min_contrast: float = 30.0, radius: int = 6):
    """Image position of the one lit LED, or None when it is not seen.

    on, off: (H, W) or (H, W, 3) frames, uint8 or float; colour frames are
    averaged over channels to grey. d = grey(on) - grey(off), negatives set to
    0. If d.max() < min_contrast, returns None. Otherwise returns (u, v) =
    (column, row) in pixels, floats: the d-weighted centroid of the pixels
    within `radius` pixels (Chebyshev distance) of the brightest pixel whose d
    is at least 0.5 * d.max(). A bright spot further away (a reflection, a
    second light) does not move the result.
    """
    on = np.asarray(on, dtype=float)
    off = np.asarray(off, dtype=float)
    if on.ndim == 3:
        on = on.mean(axis=2)
    if off.ndim == 3:
        off = off.mean(axis=2)
    d = np.clip(on - off, 0.0, None)
    peak = float(d.max())
    if peak < min_contrast:
        return None
    r0, c0 = np.unravel_index(int(np.argmax(d)), d.shape)
    rlo, rhi = max(0, r0 - radius), min(d.shape[0], r0 + radius + 1)
    clo, chi = max(0, c0 - radius), min(d.shape[1], c0 + radius + 1)
    win = d[rlo:rhi, clo:chi]
    w = np.where(win >= 0.5 * peak, win, 0.0)
    rows, cols = np.mgrid[rlo:rhi, clo:chi]
    total = w.sum()
    return float((w * cols).sum() / total), float((w * rows).sum() / total)


def find_corners(uv, n_corners: int, smooth: int = 5) -> list[int]:
    """LED indices of the strip's corners, from its track through the image.

    uv: (N, 2) floats, a NaN row for each LED not seen. Missing rows are filled
    by linear interpolation over the LED index (before the first or after the
    last seen LED: the nearest seen one). Fewer than 2 seen rows: ValueError.
    The filled track p is smoothed by a centred moving average of `smooth`
    samples (the window shrinks at the ends). The turning angle at i, for
    smooth <= i < N - smooth, is the angle in radians between p[i] -
    p[i - smooth] and p[i + smooth] - p[i] (0 where either is zero length).
    Returns up to n_corners indices, ascending: taken greedily by largest
    turning angle, skipping any within 2 * smooth of one already taken.
    n_corners == 0 returns [].
    """
    uv = np.asarray(uv, dtype=float)
    if n_corners == 0:
        return []
    p = _fill_track(uv)
    n = len(p)
    half = smooth // 2
    csum = np.vstack([np.zeros((1, 2)), np.cumsum(p, axis=0)])
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + half + 1, 0, n)
    q = (csum[hi] - csum[lo]) / (hi - lo)[:, None]
    turn = np.zeros(n)
    for i in range(smooth, n - smooth):
        a = q[i] - q[i - smooth]
        b = q[i + smooth] - q[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 0 and nb > 0:
            turn[i] = np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    taken: list[int] = []
    for i in np.argsort(-turn, kind="stable"):
        if len(taken) == n_corners:
            break
        if smooth <= i < n - smooth and all(abs(int(i) - t) >= 2 * smooth for t in taken):
            taken.append(int(i))
    return sorted(taken)


def positions_from_corners(path, count: int, corners) -> np.ndarray:
    """Room (x, y) of every LED, given which LED sits at each interior path point.

    path: K >= 2 points (x, y) in metres. corners: K - 2 LED indices matching
    path[1:-1]. LED 0 is at path[0], LED count - 1 at path[-1], and LED
    corners[k] at path[k + 1]; the LEDs between two such anchors are evenly
    spaced on the straight segment joining them. Returns (count, 2) floats.
    ValueError if len(corners) != K - 2, or the corners are not strictly
    increasing and strictly inside (0, count - 1).
    """
    path = np.asarray(path, dtype=float)
    corners = [int(c) for c in corners]
    if len(path) < 2 or len(corners) != len(path) - 2:
        raise ValueError(f"path of {len(path)} points needs {max(len(path) - 2, 0)} corners")
    anchors = [0, *corners, count - 1]
    if count < 2 or any(b <= a for a, b in zip(anchors, anchors[1:], strict=False)):
        raise ValueError(f"corners must be strictly increasing inside (0, {count - 1}): {corners}")
    out = np.empty((count, 2))
    for k, (a, b) in enumerate(zip(anchors, anchors[1:], strict=False)):
        s = np.linspace(0.0, 1.0, b - a + 1)[:, None]
        out[a : b + 1] = path[k] + s * (path[k + 1] - path[k])
    return out


def save_map(path, led_xy, uv=None) -> None:
    """Write an LED map: JSON {"count": N, "led_xy": [[x, y], ...]} and, when
    uv is given, "uv": [[u, v] or null, ...] (image positions, null for an LED
    not seen; kept for inspection only)."""
    doc: dict = {"count": len(led_xy), "led_xy": np.asarray(led_xy, dtype=float).tolist()}
    if uv is not None:
        doc["uv"] = [
            None if np.isnan(row).any() else [float(row[0]), float(row[1])]
            for row in np.asarray(uv, dtype=float)
        ]
    Path(path).write_text(json.dumps(doc))


def load_map(path, count: int) -> np.ndarray:
    """Read an LED map written by save_map. Returns led_xy as (count, 2) floats.
    ValueError if the file's count is not `count`. OSError if it is missing."""
    doc = json.loads(Path(path).read_text())
    if doc.get("count") != count:
        raise ValueError(f"{path}: map has {doc.get('count')} LEDs, expected {count}")
    xy = np.asarray(doc["led_xy"], dtype=float)
    if xy.shape != (count, 2):
        raise ValueError(f"{path}: led_xy has shape {xy.shape}, expected ({count}, 2)")
    return xy


def run_calibration(
    cfg,
    device: str = EYE_DEVICE,
    out: str = "config/led_map.json",
    level: int = 80,
    settle_s: float = 0.12,
) -> int:
    """`ledroom calibrate`: light each LED in turn, find it in the camera, write the map.

    Hardware; never called by tests (checked by the owner at Checkpoint C).
    1. Fix the camera: `v4l2-ctl -d DEVICE` with auto_exposure=1 (manual),
       gain_automatic=0, white_balance_automatic=0, and a low exposure and
       gain so a lit LED is a small spot, not a bloom. Open it with cv2.
    2. Through a DdpSender to cfg.leds.host: all LEDs off; the off frame is
       the per-pixel median of 3 grabs.
    3. For each LED i: send only LED i at (level, level, level), wait
       settle_s, discard the frames the camera buffered meanwhile, grab one,
       led_centroid(on, off). Print progress every 50 LEDs.
    4. Print how many LEDs were seen. If fewer than half: print why that may
       be (camera placement, exposure) and return 1 without writing a map.
    5. find_corners(uv, len(cfg.leds.path) - 2), positions_from_corners, then
       save_map(out, led_xy, uv). Also write out with suffix .png: the off
       frame with each seen LED's index drawn every 10 LEDs and each corner
       circled, for the owner to check. Print the corner indices.
    Leaves the strip dark and the camera released, also on error or Ctrl-C.
    Returns 0 on success.
    """
    import cv2

    n = cfg.leds.count
    try:
        uv, off = capture_track(cfg, device, level, settle_s)
    except RuntimeError as e:
        print(e)
        return 1
    seen = int((~np.isnan(uv[:, 0])).sum())
    print(f"seen {seen} of {n} LEDs")
    if seen < n / 2:
        print(
            "fewer than half of the LEDs were found: check that the camera sees the whole "
            "strip, and the exposure, gain (v4l2-ctl --list-ctrls), level and room light"
        )
        return 1
    corners = find_corners(uv, len(cfg.leds.path) - 2)
    led_xy = positions_from_corners(cfg.leds.path, n, corners)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_map(out, led_xy, uv)

    img = off.copy() if off.ndim == 3 else cv2.cvtColor(off, cv2.COLOR_GRAY2BGR)
    filled = _fill_track(uv)
    for i in range(0, n, 10):
        if not np.isnan(uv[i, 0]):
            pt = (int(round(uv[i, 0])), int(round(uv[i, 1])))
            cv2.circle(img, pt, 2, (0, 255, 0), -1)
            cv2.putText(img, str(i), pt, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
    for c in corners:
        pt = (int(round(filled[c, 0])), int(round(filled[c, 1])))
        cv2.circle(img, pt, 10, (0, 0, 255), 2)
    png = str(Path(out).with_suffix(".png"))
    cv2.imwrite(png, img)
    print(f"corner LEDs: {corners}")
    print(f"wrote {out} and {png}")
    return 0


def capture_track(
    cfg, device: str = EYE_DEVICE, level: int = 80, settle_s: float = 0.12
) -> tuple[np.ndarray, np.ndarray]:
    """Steps 1 to 3 of `run_calibration`: (uv (count, 2) with NaN for unseen LEDs, off frame).

    Hardware. Sets the camera's manual exposure, takes the dark reference, lights
    each LED in turn. Raises RuntimeError (message ready to print) when the camera
    cannot be set up or opened. Leaves the strip dark and the camera released.
    """
    import cv2

    from .ddp import DdpSender

    n = cfg.leds.count
    dark = np.zeros((n, 3), np.uint8)
    from .netfind import led_host

    sender = DdpSender(led_host(cfg), cfg.leds.port)
    cap = None
    try:
        try:
            for ctl in _CAMERA_CONTROLS:
                subprocess.run(
                    ["v4l2-ctl", "-d", device, "-c", ctl], check=True, capture_output=True
                )
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError(f"cannot set camera controls with v4l2-ctl: {e}") from e
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {device}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # a hint; V4L2 may keep its 4 buffers

        def grab():
            # grab() only dequeues a buffer: it returns at once while old frames are queued
            # and blocks for a fresh one when the queue is empty, so the last grab is new.
            for _ in range(_FLUSH_GRABS):
                if not cap.grab():
                    raise RuntimeError("camera returned no frame")
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError("camera returned no frame")
            return frame

        sender.send(dark)
        time.sleep(0.5)
        grab()  # let the new exposure settings take effect
        off = np.median(np.stack([grab() for _ in range(3)]), axis=0).astype(np.uint8)

        uv = np.full((n, 2), np.nan)
        lit = np.zeros((n, 3), np.uint8)
        for i in range(n):
            lit[:] = 0
            lit[i] = (level, level, level)
            sender.send(lit)
            time.sleep(settle_s)
            found = led_centroid(grab(), off)
            if found is not None:
                uv[i] = found
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{n} LEDs done")
        sender.send(dark)
        return uv, off
    finally:
        try:
            sender.send(dark)
        finally:
            sender.close()
            if cap is not None:
                cap.release()


def _api(port_url: str, body: dict | None = None) -> dict | None:
    """GET (or POST body as JSON) a ledroom API url; None when the service does not answer."""
    import urllib.request

    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(port_url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            return json.loads(resp.read().decode())
    except (OSError, ValueError):
        return None


_POSE_FRAMES = 20  # frames with markers that one pose averages over


def _grab_pose(device: str, intr, markers, size_m: float):
    """Open the camera as it is (automatic exposure); (Pose with rvec, mean corners by
    marker id) or None.

    Collects up to _POSE_FRAMES frames, keeps those that saw the most common set of
    known markers (the largest such set on a tie), averages each corner over them and
    solves once. The pose is not a motion test: with the eye still, poses from
    different marker subsets differ by up to ~8 cm (survey error; measured 2026-12-13),
    so callers compare the returned corners instead (_corner_shift).
    """
    from collections import Counter

    import cv2

    from . import camcal

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"cannot open camera {device}")
        return None
    seen: list[dict[int, np.ndarray]] = []
    try:
        for k in range(200):
            ok, frame = cap.read()
            if not ok or k < 15:  # the first frames are before the exposure settles
                continue
            det = camcal.detect_room_markers(frame)
            det = {i: np.asarray(c, float).reshape(4, 2) for i, c in det.items() if i in markers}
            if det:
                seen.append(det)
                if len(seen) >= _POSE_FRAMES:
                    break
    finally:
        cap.release()
    if not seen:
        return None
    counts = Counter(frozenset(d) for d in seen)
    ids = max(counts, key=lambda s: (counts[s], len(s)))
    same = [d for d in seen if frozenset(d) == ids]
    mean = {i: np.mean([d[i] for d in same], axis=0) for i in ids}
    try:
        pose = camcal.solve_pose(mean, markers, size_m, intr.K, intr.dist)
    except ValueError:
        return None
    return (pose, mean) if pose.rvec is not None else None


def _corner_shift(a: dict[int, np.ndarray], b: dict[int, np.ndarray]) -> float:
    """Mean pixel distance between the corners of markers in both a and b; inf if none."""
    common = sorted(set(a) & set(b))
    if not common:
        return float("inf")
    return float(np.mean([np.linalg.norm(a[i] - b[i], axis=1).mean() for i in common]))


def run_wall_calibration(
    cfg,
    device: str,
    camera: str,
    markers_path,
    walls: tuple[int, int],
    out: str,
    z_range: tuple[float, float] | None = None,
    pitch: float | None = None,
    level: int = 80,
) -> int:
    """`ledroom calibrate --walls A,B`: fit the strip to two surveyed walls (M17).

    Hardware; never called by tests (checked by the owner). The camera must not move
    after the pose is taken. Returns 1 without writing when the fit fails or rms > 5 px.
    """
    import cv2

    from . import camcal, stripfit

    n = cfg.leds.count
    size_m, markers = camcal.load_markers(markers_path)
    if any(w not in markers for w in walls):
        print(f"markers {walls} are not both in {markers_path}")
        return 1
    try:
        wall_a, wall_b = (stripfit.wall_from_marker(markers[w]) for w in walls)
    except ValueError as e:
        print(e)
        return 1
    intr = camcal.load_intrinsics(camcal.CONFIG_DIR / "cameras" / f"{camera}.json")
    grabbed = _grab_pose(device, intr, markers, size_m)
    if grabbed is None:
        print("no pose: the camera did not see a known room marker (is it in view and lit?)")
        return 1
    pose = grabbed[0]
    R = cv2.Rodrigues(np.array(pose.rvec))[0]
    t = np.array(pose.tvec)
    if z_range is None:
        z_range = tuple(sorted(markers[w].center[2] for w in walls))

    base = "http://localhost:8437/api"
    status = _api(f"{base}/status")
    previous = None if status is None else status.get("mode")
    if status is not None:
        _api(f"{base}/mode", {"mode": "external"})
    try:
        try:
            uv, off = capture_track(cfg, device, level, 0.12)
        except RuntimeError as e:
            print(e)
            return 1
    finally:
        if previous is not None:
            _api(f"{base}/mode", {"mode": previous})

    try:
        fit = stripfit.fit_strip(uv, R, t, intr.K, intr.dist, wall_a, wall_b, z_range, pitch=pitch)
    except ValueError as e:
        print(f"fit failed: {e}")
        return 1
    m = fit.model
    print(
        f"first={m.first} z={m.z:.3f} i_corner={m.i_corner:.1f} pitch={m.pitch * 1000:.2f} mm "
        f"length={m.pitch * (n - 1):.2f} m rms={fit.rms_px:.2f} px used={fit.n_used}/{fit.n_seen}"
    )
    path = [[round(v, 3) for v in p] for p in stripfit.strip_path(m, n)]
    print(f"path = {path}")
    if fit.rms_px > 5.0:
        print("rms over 5 px: not writing the map")
        return 1
    pts = stripfit.strip_points(m, n)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_map(out, pts[:, :2], uv)

    img = off.copy() if off.ndim == 3 else cv2.cvtColor(off, cv2.COLOR_GRAY2BGR)
    for i in range(n):
        if not np.isnan(uv[i, 0]):
            color = (0, 255, 0) if fit.inliers[i] else (0, 0, 255)
            cv2.circle(img, (int(round(uv[i, 0])), int(round(uv[i, 1]))), 2, color, -1)
    proj = stripfit.project(pts, R, t, intr.K, intr.dist)
    for i in range(0, n, 10):
        if not np.isnan(proj[i, 0]):
            cv2.circle(img, (int(round(proj[i, 0])), int(round(proj[i, 1]))), 4, (255, 128, 0), 1)
    png = str(Path(out).with_suffix(".png"))
    cv2.imwrite(png, img)
    print(f"wrote {out} and {png}")
    return 0


_AUTO_CONTROLS = ("auto_exposure=3", "gain_automatic=1", "white_balance_automatic=1")
_DARK_SHIFT = 2.0  # mean |dark before - dark after| (gray levels) above which the camera moved
_MOVE_MAX_PX = 2.0  # mean marker-corner shift (pixels) over one capture that rejects a view


def _send_limited(sender, cfg, rgb: np.ndarray) -> None:
    from . import leds

    sender.send(
        leds.limit_current(
            rgb, cfg.leds.max_current_a, cfg.leds.ma_per_channel, cfg.leds.idle_ma_per_led
        )
    )


def capture_graycode(
    cfg, device: str = EYE_DEVICE, level: int = 80, settle_s: float = 0.12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One Gray-code view (M18): (uv (count, 2) NaN for unseen, dark frame before, dark after).

    Hardware. Manual exposure as capture_track; a dark frame, then for each bit a pattern
    and its inverse (every LED lit at once, through limit_current), then a dark frame.
    Raises RuntimeError (message ready to print) when the camera cannot be set up or
    opened. Leaves the strip dark and the camera released.
    """
    import cv2

    from . import graycode
    from .ddp import DdpSender
    from .netfind import led_host

    n = cfg.leds.count
    dark = np.zeros((n, 3), np.uint8)
    sender = DdpSender(led_host(cfg), cfg.leds.port)
    cap = None
    try:
        try:
            for ctl in _CAMERA_CONTROLS:
                subprocess.run(
                    ["v4l2-ctl", "-d", device, "-c", ctl], check=True, capture_output=True
                )
        except (OSError, subprocess.CalledProcessError) as e:
            raise RuntimeError(f"cannot set camera controls with v4l2-ctl: {e}") from e
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {device}")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        def grab():
            for _ in range(_FLUSH_GRABS):
                if not cap.grab():
                    raise RuntimeError("camera returned no frame")
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError("camera returned no frame")
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

        def show(mask):
            rgb = np.zeros((n, 3), np.uint8)
            rgb[mask] = level
            _send_limited(sender, cfg, rgb)
            time.sleep(settle_s)
            return grab()

        sender.send(dark)
        time.sleep(0.5)
        grab()
        dark_before = np.median(np.stack([grab() for _ in range(3)]), axis=0).astype(np.uint8)
        pats, invs = [], []
        for mask in graycode.gray_masks(n):
            pats.append(show(mask))
            invs.append(show(~mask))
        sender.send(dark)
        time.sleep(0.3)
        dark_after = np.median(np.stack([grab() for _ in range(3)]), axis=0).astype(np.uint8)
        return graycode.decode_gray(pats, invs, n), dark_before, dark_after
    finally:
        try:
            sender.send(dark)
        finally:
            sender.close()
            if cap is not None:
                cap.release()


def _restore_auto(device: str) -> None:
    """Best effort: automatic exposure, gain and white balance again, so markers show."""
    for ctl in _AUTO_CONTROLS:
        try:
            subprocess.run(["v4l2-ctl", "-d", device, "-c", ctl], capture_output=True)
        except OSError:
            return
    time.sleep(1.0)


def run_view_calibration(
    cfg,
    device: str,
    camera: str,
    markers_path,
    walls: tuple[int, int],
    out: str,
    z_range: tuple[float, float] | None = None,
    pitch: float | None = None,
    level: int = 80,
) -> int:
    """`ledroom calibrate --walls A,B --views`: fit the strip from several camera spots (M18).

    Hardware, interactive; never called by tests. Per view: Enter captures a Gray-code view
    (pose before, `capture_graycode`, pose after); a view is rejected when the dark frames
    differ or the markers moved over _MOVE_MAX_PX pixels. After each capture the strip shows
    coverage (seen LEDs dim green, unseen dim red). `q` fits all accepted views together
    and writes what run_wall_calibration writes (same 5 px rms gate). Returns 1 without
    writing when there is no view or the fit fails.
    """
    import cv2

    from . import camcal, stripfit
    from .ddp import DdpSender
    from .netfind import led_host

    n = cfg.leds.count
    size_m, markers = camcal.load_markers(markers_path)
    if any(w not in markers for w in walls):
        print(f"markers {walls} are not both in {markers_path}")
        return 1
    try:
        wall_a, wall_b = (stripfit.wall_from_marker(markers[w]) for w in walls)
    except ValueError as e:
        print(e)
        return 1
    intr = camcal.load_intrinsics(camcal.CONFIG_DIR / "cameras" / f"{camera}.json")
    if z_range is None:
        z_range = tuple(sorted(markers[w].center[2] for w in walls))

    base = "http://localhost:8437/api"
    status = _api(f"{base}/status")
    previous = None if status is None else status.get("mode")
    if status is not None:
        _api(f"{base}/mode", {"mode": "external"})
    sender = DdpSender(led_host(cfg), cfg.leds.port)
    views: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    frames: list[np.ndarray] = []
    union = np.zeros(n, bool)
    dim = max(1, level // 4)

    def coverage() -> None:
        rgb = np.zeros((n, 3), np.uint8)
        rgb[union] = (0, dim, 0)
        rgb[~union] = (dim, 0, 0)
        _send_limited(sender, cfg, rgb)

    try:
        coverage()
        while True:
            try:
                cmd = input("aim the camera, hold still, Enter to capture, q to fit: ")
            except EOFError:
                cmd = "q"
            if cmd.strip().lower() == "q":
                break
            before = _grab_pose(device, intr, markers, size_m)
            if before is None:
                print("no pose: the camera did not see a known room marker; view skipped")
                continue
            pose_a, corners_a = before
            try:
                uv, d0, d1 = capture_graycode(cfg, device, level, 0.12)
            except RuntimeError as e:
                print(e)
                continue
            _restore_auto(device)
            after = _grab_pose(device, intr, markers, size_m)
            shift = float(np.mean(np.abs(d0.astype(float) - d1.astype(float))))
            if after is None:
                print("no pose after the capture; view rejected")
                coverage()
                continue
            px = _corner_shift(corners_a, after[1])
            if shift > _DARK_SHIFT or px > _MOVE_MAX_PX:
                print(
                    f"camera moved (dark diff {shift:.1f} of {_DARK_SHIFT}, markers "
                    f"{px:.1f} px of {_MOVE_MAX_PX}); view rejected"
                )
                coverage()
                continue
            seen = ~np.isnan(uv).any(axis=1)
            union |= seen
            R = cv2.Rodrigues(np.array(pose_a.rvec))[0]
            views.append((uv, R, np.array(pose_a.tvec)))
            frames.append(d0)
            print(
                f"view {len(views)}: {int(seen.sum())} LEDs seen; union {int(union.sum())} of {n}"
            )
            coverage()
    finally:
        try:
            sender.send(np.zeros((n, 3), np.uint8))
        finally:
            sender.close()
            if previous is not None:
                _api(f"{base}/mode", {"mode": previous})

    if not views:
        print("no views captured; nothing to fit")
        return 1
    try:
        fit = stripfit.fit_strip_views(
            views, intr.K, intr.dist, wall_a, wall_b, z_range, pitch=pitch
        )
    except ValueError as e:
        print(f"fit failed: {e}")
        return 1
    m = fit.model
    for k, r in enumerate(stripfit.view_rms(m, views, intr.K, intr.dist), 1):
        print(f"view {k}: rms {r:.2f} px")
    print(
        f"first={m.first} z={m.z:.3f} i_corner={m.i_corner:.1f} pitch={m.pitch * 1000:.2f} mm "
        f"length={m.pitch * (n - 1):.2f} m rms={fit.rms_px:.2f} px used={fit.n_used}/{fit.n_seen}"
    )
    path = [[round(v, 3) for v in p] for p in stripfit.strip_path(m, n)]
    print(f"path = {path}")
    if fit.rms_px > 5.0:
        print("rms over 5 px: not writing the map")
        return 1
    pts = stripfit.strip_points(m, n)
    uv_union = np.full((n, 2), np.nan)
    for uv, _, _ in reversed(views):  # the first view that saw an LED gives its centroid
        s = ~np.isnan(uv).any(axis=1)
        uv_union[s] = uv[s]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_map(out, pts[:, :2], uv_union)

    uv0, R0, t0 = views[0]
    img = cv2.cvtColor(frames[0], cv2.COLOR_GRAY2BGR) if frames[0].ndim == 2 else frames[0].copy()
    for i in range(n):
        if not np.isnan(uv0[i, 0]):
            color = (0, 255, 0) if fit.inliers[i] else (0, 0, 255)
            cv2.circle(img, (int(round(uv0[i, 0])), int(round(uv0[i, 1]))), 2, color, -1)
    proj = stripfit.project(pts, R0, t0, intr.K, intr.dist)
    for i in range(0, n, 10):
        if not np.isnan(proj[i, 0]):
            cv2.circle(img, (int(round(proj[i, 0])), int(round(proj[i, 1]))), 4, (255, 128, 0), 1)
    png = str(Path(out).with_suffix(".png"))
    cv2.imwrite(png, img)
    print(f"wrote {out} and {png} (picture: view 1)")
    return 0
