"""Private ctypes reader for the Kinect v1 through libfreenect_sync (used by scripts/camera-live).

Kept apart from ``ledroom.kinect.DepthSource`` (the M15 stub, which Pong owns): this one also
reads the colour image, and asks for FREENECT_DEPTH_REGISTERED, depth in millimetres already
aligned pixel-for-pixel with the colour image, so a marker corner found in the colour frame
indexes the depth frame directly.

Enum values checked against /usr/include/libfreenect.h on the Pi (libfreenect 0.5.3,
2026-12-12): FREENECT_VIDEO_RGB = 0; FREENECT_DEPTH_REGISTERED = 4, FREENECT_DEPTH_MM = 5.
libfreenect_sync has no argument to choose subdevices (motor, camera, audio); whether it leaves
the microphone array to another process is checked on the Pi by running the bridge next to the
ledroom service (docs/CAMERA_CALIBRATION.md).

Only one process may own the camera, so on the Pi this class is used by ``scripts/kinect-bridge``
alone; everything else reads the bridge's outputs (v4l2loopback colour, ``ledroom.kinect_shm``).
"""

from __future__ import annotations

import ctypes
import ctypes.util

import numpy as np

VIDEO_RGB = 0
DEPTH_REGISTERED = 4
DEPTH_MM = 5
SHAPE = (480, 640)

INSTALL_HINT = (
    "libfreenect_sync not found. On the Pi: sudo apt install libfreenect0.5t64 libfreenect-dev"
    " (the PS3 Eye and the V4L2 Kinect colour image work without it)."
)


class KinectSync:
    """Colour (BGR uint8) and depth (uint16 mm, 0 = no reading) frames from Kinect ``index``."""

    def __init__(self, index: int = 0, depth_format: int = DEPTH_REGISTERED):
        name = ctypes.util.find_library("freenect_sync") or "libfreenect_sync.so"
        try:
            self._lib = ctypes.CDLL(name)
        except OSError as e:
            raise OSError(INSTALL_HINT) from e
        self.index, self.depth_format = index, depth_format
        for fn in (self._lib.freenect_sync_get_depth, self._lib.freenect_sync_get_video):
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_int,
                ctypes.c_int,
            ]
            fn.restype = ctypes.c_int

    def _get(self, fn, fmt: int, ctype, shape: tuple[int, ...]) -> np.ndarray:
        data, stamp = ctypes.c_void_p(), ctypes.c_uint32()
        rc = fn(ctypes.byref(data), ctypes.byref(stamp), self.index, fmt)
        if rc != 0 or not data.value:
            raise OSError(
                "freenect_sync read failed: no Kinect, or gspca_kinect still holds the camera"
            )
        n = int(np.prod(shape))
        arr = np.ctypeslib.as_array(ctypes.cast(data, ctypes.POINTER(ctype)), shape=(n,))
        return arr.reshape(shape).copy()  # the library owns the buffer

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """(bgr (480, 640, 3) uint8, depth (480, 640) uint16 mm)."""
        rgb = self._get(self._lib.freenect_sync_get_video, VIDEO_RGB, ctypes.c_uint8, (*SHAPE, 3))
        depth = self._get(
            self._lib.freenect_sync_get_depth, self.depth_format, ctypes.c_uint16, SHAPE
        )
        return rgb[:, :, ::-1].copy(), depth

    def close(self) -> None:
        self._lib.freenect_sync_stop()
