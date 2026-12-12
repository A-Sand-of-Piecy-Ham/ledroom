"""M2: sample conversion, the ring buffer, device lookup and WAV I/O.

ArrayStream, list_devices and record need sounddevice and real arrays: they are
checked by hand on the Pi at Checkpoint B.
"""

import numpy as np
import pytest

from ledroom.capture import RingBuffer, find_device, read_wav, to_float, write_wav

# --- to_float -------------------------------------------------------------------------


def test_to_float_int16_scales_to_full_scale():
    out = to_float(np.array([[-32768, 0, 16384, 32767]], np.int16), "int16")
    assert out.dtype == np.float32 and out.shape == (1, 4)
    assert np.allclose(out, [[-1.0, 0.0, 0.5, 32767 / 32768]])


def test_to_float_int32_scales_to_full_scale():
    out = to_float(np.array([[-(2**31), 2**30], [0, 2**31 - 1]], np.int32), "int32")
    assert out.dtype == np.float32
    assert np.allclose(out, [[-1.0, 0.5], [0.0, 1.0]], atol=1e-6)


def test_to_float_gain_and_no_clipping():
    x = np.array([[16384]], np.int16)
    assert to_float(x, "int16", 20.0)[0, 0] == pytest.approx(5.0, rel=1e-5)
    assert to_float(x, "int16", 6.0206)[0, 0] == pytest.approx(1.0, rel=1e-4)  # over full scale
    assert to_float(x, "int16", -20.0)[0, 0] == pytest.approx(0.05, rel=1e-5)


@pytest.mark.parametrize("bad", ["float32", "int8", "", "INT16"])
def test_to_float_rejects_other_dtypes(bad):
    with pytest.raises(ValueError):
        to_float(np.zeros((2, 2), np.int16), bad)


# --- RingBuffer -----------------------------------------------------------------------


def _ramp(a: int, b: int, ch: int = 2) -> np.ndarray:
    return np.repeat(np.arange(a, b, dtype=np.float32)[:, None], ch, axis=1)


def test_ring_pads_with_zeros_before_it_is_full():
    rb = RingBuffer(8, 2)
    rb.write(_ramp(1, 6))
    out = rb.latest(8)
    assert out.shape == (8, 2) and out.dtype == np.float32
    assert np.array_equal(out[:, 0], [0, 0, 0, 1, 2, 3, 4, 5])
    assert np.array_equal(rb.latest(3)[:, 0], [3, 4, 5])
    assert rb.total == 5


def test_ring_empty_reads_zeros():
    rb = RingBuffer(4, 3)
    assert rb.total == 0 and not rb.latest(4).any() and rb.latest(4).shape == (4, 3)


def test_ring_wraps_and_keeps_order():
    rb = RingBuffer(8, 2)
    rb.write(_ramp(0, 5))
    rb.write(_ramp(5, 10))
    assert np.array_equal(rb.latest(8)[:, 0], np.arange(2, 10))
    assert np.array_equal(rb.latest(4)[:, 0], [6, 7, 8, 9])
    assert rb.total == 10


def test_ring_many_small_writes_across_the_wrap():
    rb = RingBuffer(8, 1)
    for k in range(0, 40, 3):
        rb.write(_ramp(k, min(k + 3, 40), 1))
    assert np.array_equal(rb.latest(8)[:, 0], np.arange(32, 40))
    assert rb.total == 40


def test_ring_oversize_block_keeps_the_newest_part():
    rb = RingBuffer(8, 2)
    rb.write(_ramp(0, 20))
    assert np.array_equal(rb.latest(8)[:, 0], np.arange(12, 20))
    assert rb.total == 20


def test_ring_block_exactly_capacity():
    rb = RingBuffer(8, 2)
    rb.write(_ramp(0, 8))
    assert np.array_equal(rb.latest(8)[:, 0], np.arange(8))


def test_ring_latest_is_a_copy():
    rb = RingBuffer(4, 1)
    rb.write(_ramp(1, 5, 1))
    rb.latest(4)[:] = 99
    assert np.array_equal(rb.latest(4)[:, 0], [1, 2, 3, 4])


def test_ring_asking_for_more_than_capacity_raises():
    with pytest.raises(ValueError):
        RingBuffer(8, 2).latest(9)


# --- find_device ----------------------------------------------------------------------

DEVICES = [
    {"name": "HDA Intel PCH: ALC (hw:0,0)", "max_input_channels": 2},
    {"name": "HDMI Output (hw:0,3)", "max_input_channels": 0},
    {"name": "Kinect USB Audio: - (hw:2,0)", "max_input_channels": 4},
    {"name": "USB Camera-B4.09.24.1: Audio (hw:3,0)", "max_input_channels": 4},
]


def test_find_device_substring_case_insensitive():
    assert find_device("kinect", DEVICES) == 2
    assert find_device("USB Camera-B4", DEVICES) == 3
    assert find_device("KINECT USB AUDIO", DEVICES) == 2


def test_find_device_returns_the_first_match():
    devs = DEVICES + [{"name": "Another Kinect", "max_input_channels": 4}]
    assert find_device("kinect", devs) == 2


def test_find_device_needs_enough_input_channels():
    assert find_device("hda", DEVICES, min_channels=2) == 0
    with pytest.raises(LookupError):
        find_device("hda", DEVICES)  # only 2 inputs, 4 wanted
    with pytest.raises(LookupError):
        find_device("hdmi", DEVICES, min_channels=1)  # output only


def test_find_device_error_lists_the_input_devices():
    with pytest.raises(LookupError) as e:
        find_device("nothing like it", DEVICES)
    msg = str(e.value)
    assert "Kinect USB Audio" in msg and "USB Camera-B4.09.24.1" in msg and "HDA Intel" in msg
    assert "HDMI Output" not in msg  # not an input device


# --- WAV ------------------------------------------------------------------------------


def test_wav_round_trip_four_channels(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.9, 0.9, (1000, 4)).astype(np.float32)
    p = tmp_path / "a.wav"
    write_wav(p, x, 16000)
    y, rate = read_wav(p)
    assert rate == 16000 and y.shape == (1000, 4) and y.dtype == np.float32
    assert np.abs(y - x).max() <= 2**-15 + 1e-7  # within one 16-bit step


def test_wav_mono_shape(tmp_path):
    x = np.linspace(-0.5, 0.5, 200, dtype=np.float32)[:, None]
    write_wav(tmp_path / "m.wav", x, 8000)
    y, rate = read_wav(tmp_path / "m.wav")
    assert rate == 8000 and y.shape == (200, 1)
    assert np.abs(y - x).max() <= 2**-15 + 1e-7


def test_wav_clips_and_stays_below_one(tmp_path):
    x = np.array([[2.0], [-3.0], [1.0], [0.0]], np.float32)
    write_wav(tmp_path / "c.wav", x, 16000)
    y, _ = read_wav(tmp_path / "c.wav")
    assert y.max() < 1.0 and y.min() >= -1.0
    assert y[0, 0] > 0.999 and y[1, 0] == pytest.approx(-1.0) and y[3, 0] == 0.0


def test_wav_is_16_bit_pcm(tmp_path):
    import wave

    write_wav(tmp_path / "w.wav", np.zeros((10, 2), np.float32), 16000)
    with wave.open(str(tmp_path / "w.wav")) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 2 and w.getframerate() == 16000
