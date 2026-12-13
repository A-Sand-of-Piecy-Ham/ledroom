"""Registered Kinect depth shared through /dev/shm (writer: scripts/kinect-bridge).

File ``/dev/shm/kinect-depth`` (``DEFAULT_PATH``), little-endian, one writer, any number of readers:

    offset  size  field
    0       8     magic ``b"KDEPTH01"``
    8       4     width  (uint32, 640)
    12      4     height (uint32, 480)
    16      8     seq    (uint64, seqlock counter: odd while the writer is inside the frame)
    24      8     time_ns (uint64, wall clock ``time.time_ns()`` when the frame was published)
    32      32    reserved, zero
    64      w*h*2 depth, uint16 millimetres, row-major, aligned pixel-for-pixel with the colour
                  image (FREENECT_DEPTH_REGISTERED); 0 means no reading

The frame counter is ``seq // 2``: it goes up by one per published frame and starts at 1 for the
first frame of a file. A reader copies the payload between two reads of ``seq`` and keeps the copy
only when both reads are equal and even (a seqlock), so it never sees a torn frame and never
blocks the writer. The writer truncates the file in place and never unlinks it, so a reader's
mapping stays valid across a bridge restart.
"""

from __future__ import annotations

import mmap
import os
import struct
import time
from pathlib import Path

import numpy as np

DEFAULT_PATH = "/dev/shm/kinect-depth"
MAGIC = b"KDEPTH01"
HEADER_FMT = "<8sIIQQ32x"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 64
_SEQ_OFFSET = 16  # struct offset of seq; time_ns follows at 24


class DepthWriter:
    """Single writer of the depth file. ``publish`` is one call per frame."""

    def __init__(self, path: str | Path = DEFAULT_PATH, shape: tuple[int, int] = (480, 640)):
        self.shape = shape
        self.size = HEADER_SIZE + shape[0] * shape[1] * 2
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            os.ftruncate(fd, self.size)
            self._map = mmap.mmap(fd, self.size)
        finally:
            os.close(fd)
        old_seq = struct.unpack_from("<Q", self._map, _SEQ_OFFSET)[0]
        if self._map[:8] != MAGIC:
            old_seq = 0
        # Continue the counter across restarts (rounded up to even) so a reader's "newer than"
        # test keeps working; rewrite the header with seq even (no frame in progress).
        self._seq = old_seq + (old_seq & 1)
        struct.pack_into(HEADER_FMT, self._map, 0, MAGIC, shape[1], shape[0], self._seq, 0)

    def publish(self, depth: np.ndarray, time_ns: int | None = None) -> int:
        """Store a (h, w) uint16 frame; returns the new frame counter."""
        if depth.shape != self.shape or depth.dtype != np.uint16:
            raise ValueError(f"need {self.shape} uint16, got {depth.shape} {depth.dtype}")
        stamp = time.time_ns() if time_ns is None else time_ns
        self._seq += 1  # odd: frame in progress
        struct.pack_into("<Q", self._map, _SEQ_OFFSET, self._seq)
        self._map[HEADER_SIZE : self.size] = np.ascontiguousarray(depth).tobytes()
        struct.pack_into("<Q", self._map, _SEQ_OFFSET + 8, stamp)
        self._seq += 1  # even: frame complete
        struct.pack_into("<Q", self._map, _SEQ_OFFSET, self._seq)
        return self._seq // 2

    def close(self) -> None:
        self._map.close()


class DepthReader:
    """Reader of the depth file; opens it lazily, so it may start before the bridge does."""

    def __init__(self, path: str | Path = DEFAULT_PATH):
        self.path = str(path)
        self._map: mmap.mmap | None = None

    def _open(self) -> bool:
        if self._map is not None:
            return True
        try:
            with open(self.path, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if size < HEADER_SIZE:
                    return False
                self._map = mmap.mmap(f.fileno(), size, access=mmap.ACCESS_READ)
        except OSError:
            return False
        return True

    def read(self) -> tuple[np.ndarray, int, float] | None:
        """(depth (h, w) uint16 mm copy, frame counter, wall-clock seconds), or None.

        None when the file is missing, no frame was ever published, or the writer kept
        overwriting for a few attempts.
        """
        if not self._open():
            return None
        m = self._map
        magic, w, h, _, _ = struct.unpack_from(HEADER_FMT, m, 0)
        if magic != MAGIC or HEADER_SIZE + w * h * 2 > len(m):
            return None
        for _ in range(5):
            s1 = struct.unpack_from("<Q", m, _SEQ_OFFSET)[0]
            if s1 == 0 or s1 & 1:
                time.sleep(0.001)
                continue
            stamp = struct.unpack_from("<Q", m, _SEQ_OFFSET + 8)[0]
            raw = bytes(m[HEADER_SIZE : HEADER_SIZE + w * h * 2])
            if struct.unpack_from("<Q", m, _SEQ_OFFSET)[0] == s1:
                depth = np.frombuffer(raw, dtype=np.uint16).reshape(h, w)
                return depth, s1 // 2, stamp / 1e9
        return None

    def age_s(self) -> float | None:
        """Seconds since the last published frame, or None when there is none."""
        got = self.read()
        return None if got is None else time.time() - got[2]

    def close(self) -> None:
        if self._map is not None:
            self._map.close()
            self._map = None


DEFAULT_INTRINSICS = Path(__file__).resolve().parent.parent / "config" / "cameras" / "kinect.json"


def load_depth_correction(path: str | Path = DEFAULT_INTRINSICS) -> tuple[float, float]:
    """(scale, offset_m) so that true depth = scale * measured + offset_m.

    Read from the ``depth_correction`` block that ``survey resolve --write`` puts in the
    Kinect's intrinsics file. (1.0, 0.0) when the file or the block is missing. The block is
    fitted against the camera's own scale (marker size and fx), and a recalibration rewrites
    the file without it, which is right: a new fx needs a new fit.
    """
    import json

    try:
        d = json.loads(Path(path).read_text()).get("depth_correction") or {}
    except (OSError, ValueError):
        return 1.0, 0.0
    return float(d.get("scale", 1.0)), float(d.get("offset_m", 0.0))


def depth_to_m(depth_mm: np.ndarray, correction: tuple[float, float] = (1.0, 0.0)) -> np.ndarray:
    """Corrected depth in metres (float32); 0 (no reading) stays 0."""
    scale, offset = correction
    z = depth_mm.astype(np.float32) / 1000.0
    return np.where(depth_mm > 0, scale * z + offset, 0.0).astype(np.float32)
