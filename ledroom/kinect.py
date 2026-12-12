"""Kinect v1 depth for Pong. Hardware only: no test calls this module's classes. Stubs for M15.

Route found on the Pi (Debian 13 trixie, arm64, Python 3.13) 2026-12-12: apt has
`libfreenect0.5t64` and `libfreenect-dev` (which ships `libfreenect_sync.so` and
`libfreenect_sync.h`) but no `python3-freenect`, and PyPI's `freenect` 0.1.0 is an
sdist-only third-party wrapper. So DepthSource calls `libfreenect_sync` through
`ctypes`: nothing to build, no Python extra. Setup is `sudo apt install
libfreenect0.5t64 libfreenect-dev` plus unbinding the kernel's `gspca_kinect`
driver (it holds the camera; the Kinect's audio is a separate USB device and
stays), for example `/etc/modprobe.d/blacklist-gspca-kinect.conf` with
`blacklist gspca_kinect`, then a reboot or `rmmod gspca_kinect`.
"""

from __future__ import annotations

import numpy as np

DEPTH_SHAPE = (480, 640)


class DepthSource:
    """Depth frames from the first Kinect, via libfreenect_sync.

    ctypes is imported inside the methods, like sounddevice in capture.py, so
    importing this module works anywhere. __init__ locates the library
    (ctypes.util.find_library("freenect_sync"), else "libfreenect_sync.so") and
    raises OSError with the install hint above when it is missing.
    """

    def __init__(self, index: int = 0):
        raise NotImplementedError("M15: DepthSource.__init__")

    def read(self) -> np.ndarray:
        """Block for the next frame: (480, 640) uint16 millimetres, 0 = no reading.

        Calls freenect_sync_get_depth(&data, &timestamp, index,
        FREENECT_DEPTH_MM) (format value 5 in libfreenect.h: verify it against
        the installed header before relying on it) and copies the buffer, which the
        library owns, into a new array. Raises OSError when the call returns
        nonzero (no Kinect, or gspca_kinect still bound).
        """
        raise NotImplementedError("M15: DepthSource.read")

    def close(self) -> None:
        """freenect_sync_stop(): release the camera. Safe to call twice."""
        raise NotImplementedError("M15: DepthSource.close")
