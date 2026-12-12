"""Multi-channel capture from the mic arrays, plus WAV I/O. Stubs for M2.

Only ArrayStream touches sounddevice, and imports it inside start(), so the
rest of the package and the tests run without PortAudio installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ArrayConfig


def to_float(block: np.ndarray, dtype: str, gain_db: float = 0.0) -> np.ndarray:
    """Convert native samples to float32 full-scale [-1, 1).

    int16 divides by 2**15, int32 by 2**31, then multiplies by 10**(gain_db/20).
    Output is not clipped. Raises ValueError for any other dtype string.
    """
    raise NotImplementedError("M2: to_float")


class RingBuffer:
    """Fixed-capacity buffer of the newest samples, one per array. Thread-safe.

    The audio callback writes; the app loop reads with latest().
    """

    def __init__(self, capacity: int, channels: int):
        raise NotImplementedError("M2: RingBuffer.__init__")

    def write(self, block: np.ndarray) -> None:
        """Append (n, channels) float32. A block longer than capacity keeps its newest part."""
        raise NotImplementedError("M2: RingBuffer.write")

    def latest(self, n: int) -> np.ndarray:
        """The newest n samples as a new (n, channels) float32 array, oldest first.

        Zero-padded at the start when fewer than n have been written.
        Raises ValueError if n > capacity.
        """
        raise NotImplementedError("M2: RingBuffer.latest")

    @property
    def total(self) -> int:
        """Samples written since creation (counts overwritten ones too)."""
        raise NotImplementedError("M2: RingBuffer.total")


def find_device(substring: str, devices: list[dict], min_channels: int = 4) -> int:
    """Index of the first input device whose name contains substring (case-insensitive).

    devices: the list sounddevice.query_devices() returns (dicts with "name" and
    "max_input_channels"). Only devices with at least min_channels inputs count.
    Raises LookupError whose message lists every input device name.
    """
    raise NotImplementedError("M2: find_device")


class ArrayStream:
    """Live capture from one array into a RingBuffer.

    Opens a sounddevice.InputStream with the array's native dtype, all channels
    of len(cfg.mic_x), at `rate`; the callback converts with to_float (applying
    cfg.gain_db) and writes to self.buffer. Overflow is counted in self.overflows,
    never raised. Usable as a context manager (start on enter, stop on exit).
    Checked by hand on the Pi at Checkpoint B, not by tests.
    """

    def __init__(self, cfg: ArrayConfig, rate: int, capacity_s: float = 2.0):
        raise NotImplementedError("M2: ArrayStream.__init__")

    def start(self) -> None:
        raise NotImplementedError("M2: ArrayStream.start")

    def stop(self) -> None:
        raise NotImplementedError("M2: ArrayStream.stop")

    def latest(self, n: int) -> np.ndarray:
        return self.buffer.latest(n)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


def write_wav(path: str | Path, samples: np.ndarray, rate: int) -> None:
    """Write (n, C) float samples as 16-bit PCM WAV, clipping to [-1, 1)."""
    raise NotImplementedError("M2: write_wav")


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV as ((n, C) float32 in [-1, 1), rate). Mono gives C = 1."""
    raise NotImplementedError("M2: read_wav")


def list_devices() -> str:
    """Human-readable list of input devices (index, name, channels, default rate). CLI use."""
    raise NotImplementedError("M2: list_devices")


def record(
    arrays: tuple[ArrayConfig, ...], rate: int, seconds: float, outdir: str | Path
) -> list[Path]:
    """Record every array at once for `seconds` into outdir/<name>.wav; return the paths.

    Used for clap calibration and for collecting classifier data.
    """
    raise NotImplementedError("M2: record")
