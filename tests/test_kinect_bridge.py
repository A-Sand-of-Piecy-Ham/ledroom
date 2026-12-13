"""Kinect bridge pieces that need no hardware: the shm round trip and the loopback packing."""

import struct

import numpy as np
import pytest

from ledroom import kinect_shm, v4l2_out


def test_shm_round_trip(tmp_path):
    path = tmp_path / "depth"
    rd = kinect_shm.DepthReader(path)
    assert rd.read() is None  # no file yet
    w = kinect_shm.DepthWriter(path)
    assert rd.read() is None  # file, no frame yet
    depth = (np.arange(480 * 640, dtype=np.uint32) % 4000).astype(np.uint16).reshape(480, 640)
    assert w.publish(depth, time_ns=1_500_000_000) == 1
    got, count, stamp = rd.read()
    assert count == 1 and stamp == 1.5
    assert got.dtype == np.uint16 and np.array_equal(got, depth)
    assert w.publish(depth + 1, time_ns=2_000_000_000) == 2
    got, count, _ = rd.read()
    assert count == 2 and int(got[0, 1]) == 2


def test_shm_reader_copy_and_restart(tmp_path):
    path = tmp_path / "depth"
    w = kinect_shm.DepthWriter(path)
    w.publish(np.zeros((480, 640), np.uint16))
    rd = kinect_shm.DepthReader(path)
    first, _, _ = rd.read()
    w.publish(np.full((480, 640), 7, np.uint16))
    assert first.max() == 0  # a copy, not a view of the live map
    w2 = kinect_shm.DepthWriter(path)  # bridge restart keeps the counter going
    assert w2.publish(np.full((480, 640), 9, np.uint16)) == 3
    got, count, _ = rd.read()  # the old mapping still sees the new writer
    assert count == 3 and got[0, 0] == 9


def test_shm_odd_seq_is_not_read(tmp_path):
    path = tmp_path / "depth"
    w = kinect_shm.DepthWriter(path)
    w.publish(np.ones((480, 640), np.uint16))
    struct.pack_into("<Q", w._map, 16, 3)  # frame "in progress"
    assert kinect_shm.DepthReader(path).read() is None


def test_shm_rejects_wrong_frame(tmp_path):
    w = kinect_shm.DepthWriter(tmp_path / "depth")
    with pytest.raises(ValueError):
        w.publish(np.zeros((480, 640), np.float32))


def test_header_layout():
    assert kinect_shm.HEADER_SIZE == 64


def test_s_fmt_packing():
    assert v4l2_out.VIDIOC_S_FMT == 0xC0D05605  # _IOWR('V', 5, 208 bytes)
    buf = v4l2_out.pack_format(640, 480, v4l2_out.FOURCC_BGR24)
    assert len(buf) == 208
    typ, w, h, fourcc, field, bpl, size, cs = struct.unpack_from("<I4xIIIIIII", buf)
    assert (typ, w, h, field) == (2, 640, 480, 1)
    assert fourcc == int.from_bytes(b"BGR3", "little")
    assert (bpl, size) == (1920, 640 * 480 * 3)
    yuyv = struct.unpack_from("<I4xIIIIIII", v4l2_out.pack_format(640, 480, v4l2_out.FOURCC_YUYV))
    assert (yuyv[3], yuyv[5], yuyv[6]) == (int.from_bytes(b"YUYV", "little"), 1280, 640 * 480 * 2)


def test_frame_bytes():
    bgr = np.zeros((4, 6, 3), np.uint8)
    bgr[..., 2] = 255  # pure red
    assert len(v4l2_out.frame_bytes(bgr)) == 4 * 6 * 3
    yuyv = v4l2_out.bgr_to_yuyv(bgr)
    assert yuyv.shape == (4, 12)
    y, u, v = yuyv[0, 0], yuyv[0, 1], yuyv[0, 3]
    assert abs(int(y) - 76) <= 1 and int(u) < 128 < int(v)  # BT.601 red: Y 76, U 85, V 255
    assert len(v4l2_out.frame_bytes(bgr, v4l2_out.FOURCC_YUYV)) == 4 * 6 * 2
