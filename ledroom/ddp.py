"""DDP (Distributed Display Protocol) sender for WLED. Implemented in the frame (M0).

Header, 10 bytes, big-endian (struct "!BBBBIH"):
    flags   0x40 (version 1), | 0x01 (push) on the last packet of a frame
    seq     1..15, cycling; 0 would mean "no sequence"
    type    0x0B: RGB, 8 bits per channel (C=0, R=0, TTT=001, SSS=011)
    id      1: default output device
    offset  byte offset of this packet's data within the frame
    length  bytes of data in this packet
WLED listens on UDP 4048 and treats a frame as RGBW only when TTT == 011.
"""

from __future__ import annotations

import socket
import struct

import numpy as np

PORT = 4048
MAX_DATA = 1440  # bytes per packet: 480 RGB pixels, keeps a packet under a 1500 MTU
FLAG_VER1 = 0x40
FLAG_PUSH = 0x01
TYPE_RGB8 = 0x0B
DEST_ID = 1
_HEADER = struct.Struct("!BBBBIH")


def build_packets(rgb: np.ndarray, seq: int) -> list[bytes]:
    """Split one frame into DDP packets.

    rgb: (N, 3) uint8, LED 0 first. seq: 1..15. Returns at least one packet;
    only the last carries the push flag. Raises ValueError on a bad shape,
    dtype or seq.
    """
    if rgb.ndim != 2 or rgb.shape[1] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"rgb must be (N, 3) uint8, got {rgb.shape} {rgb.dtype}")
    if not 1 <= seq <= 15:
        raise ValueError(f"seq must be 1..15, got {seq}")
    data = rgb.tobytes()
    chunks = [data[i : i + MAX_DATA] for i in range(0, len(data), MAX_DATA)] or [b""]
    out = []
    for k, chunk in enumerate(chunks):
        flags = FLAG_VER1 | (FLAG_PUSH if k == len(chunks) - 1 else 0)
        out.append(_HEADER.pack(flags, seq, TYPE_RGB8, DEST_ID, k * MAX_DATA, len(chunk)) + chunk)
    return out


class DdpSender:
    """Sends frames to one WLED host. Not thread-safe; one sender per loop."""

    def __init__(self, host: str, port: int = PORT):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.seq = 0

    def send(self, rgb: np.ndarray) -> None:
        """Send one frame. A dropped UDP packet is not retried: the next frame replaces it."""
        self.seq = self.seq % 15 + 1
        for pkt in build_packets(rgb, self.seq):
            self.sock.sendto(pkt, self.addr)

    def close(self) -> None:
        self.sock.close()
