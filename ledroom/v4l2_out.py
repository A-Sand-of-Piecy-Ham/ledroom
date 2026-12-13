"""Write frames into a v4l2loopback device with plain ioctl + write (no extra libraries).

Used by scripts/kinect-bridge. ``VIDIOC_S_FMT`` on the output side fixes the frame format that
readers (``cv2.VideoCapture(dev, CAP_V4L2)``) then get; ``os.write`` of one whole frame
publishes it.
"""

from __future__ import annotations

import fcntl
import os
import struct

import numpy as np

V4L2_BUF_TYPE_VIDEO_OUTPUT = 2
V4L2_FIELD_NONE = 1
V4L2_COLORSPACE_SRGB = 8
FOURCC_BGR24 = struct.unpack("<I", b"BGR3")[0]
FOURCC_YUYV = struct.unpack("<I", b"YUYV")[0]
_FORMAT_SIZE = 208  # sizeof(struct v4l2_format) on 64-bit: type + pad + 200-byte union


def _iowr(typ: str, nr: int, size: int) -> int:
    """Linux _IOWR(typ, nr, size) for an ioctl code."""
    return (3 << 30) | (size << 16) | (ord(typ) << 8) | nr


VIDIOC_S_FMT = _iowr("V", 5, _FORMAT_SIZE)

BYTES_PER_PIXEL = {FOURCC_BGR24: 3, FOURCC_YUYV: 2}


def pack_format(width: int, height: int, fourcc: int = FOURCC_BGR24) -> bytes:
    """A ``struct v4l2_format`` (output type, pix member) ready for VIDIOC_S_FMT."""
    bpp = BYTES_PER_PIXEL[fourcc]
    pix = struct.pack(
        "<IIIIIIII",
        width,
        height,
        fourcc,
        V4L2_FIELD_NONE,
        width * bpp,  # bytesperline
        width * height * bpp,  # sizeimage
        V4L2_COLORSPACE_SRGB,
        0,  # priv
    )
    return struct.pack("<I4x", V4L2_BUF_TYPE_VIDEO_OUTPUT) + pix.ljust(200, b"\0")


def bgr_to_yuyv(bgr: np.ndarray) -> np.ndarray:
    """BT.601 full-range BGR (h, w, 3) uint8 to packed YUYV (h, w*2) uint8; w must be even."""
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 128 + (b - y) * 0.564
    v = 128 + (r - y) * 0.713
    out = np.empty((bgr.shape[0], bgr.shape[1] * 2), np.uint8)
    out[:, 0::4] = y[:, 0::2].clip(0, 255)
    out[:, 1::4] = ((u[:, 0::2] + u[:, 1::2]) / 2).clip(0, 255)
    out[:, 2::4] = y[:, 1::2].clip(0, 255)
    out[:, 3::4] = ((v[:, 0::2] + v[:, 1::2]) / 2).clip(0, 255)
    return out


def frame_bytes(bgr: np.ndarray, fourcc: int = FOURCC_BGR24) -> bytes:
    """One frame in the wire format of ``fourcc``."""
    if fourcc == FOURCC_BGR24:
        return np.ascontiguousarray(bgr).tobytes()
    if fourcc == FOURCC_YUYV:
        return bgr_to_yuyv(bgr).tobytes()
    raise ValueError(f"unsupported fourcc {fourcc:#x}")


class LoopbackWriter:
    """Opens ``device`` as the v4l2loopback writer and sets its format."""

    def __init__(self, device: str, width: int, height: int, fourcc: int = FOURCC_BGR24):
        self.fourcc = fourcc
        self.fd = os.open(device, os.O_WRONLY)
        try:
            fcntl.ioctl(self.fd, VIDIOC_S_FMT, bytearray(pack_format(width, height, fourcc)))
        except OSError:
            os.close(self.fd)
            raise

    def write(self, bgr: np.ndarray) -> None:
        self.write_bytes(frame_bytes(bgr, self.fourcc))

    def write_bytes(self, data: bytes) -> None:
        """Publish an already packed frame (``frame_bytes``), e.g. one frame to several devices."""
        os.write(self.fd, data)

    def close(self) -> None:
        os.close(self.fd)
