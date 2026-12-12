"""Multi-channel capture from the mic arrays, plus WAV I/O.

Only ArrayStream, list_devices and record touch sounddevice, and they import it
at call time, so the rest of the package and the tests run without PortAudio
installed.
"""

from __future__ import annotations

import threading
import time
import wave
from pathlib import Path

import numpy as np

from .config import ArrayConfig

# Divisor that maps each native integer dtype to full scale.
_FULL_SCALE = {"int16": 2.0**15, "int32": 2.0**31}


def to_float(block: np.ndarray, dtype: str, gain_db: float = 0.0) -> np.ndarray:
    """Convert native samples to float32 full-scale [-1, 1).

    int16 divides by 2**15, int32 by 2**31, then multiplies by 10**(gain_db/20).
    Output is not clipped. Raises ValueError for any other dtype string.
    """
    if dtype not in _FULL_SCALE:
        raise ValueError(
            f"unsupported sample dtype {dtype!r}; expected one of {sorted(_FULL_SCALE)}"
        )
    scale = 10.0 ** (gain_db / 20.0) / _FULL_SCALE[dtype]
    return (np.asarray(block, dtype=np.float64) * scale).astype(np.float32)


class RingBuffer:
    """Fixed-capacity buffer of the newest samples, one per array. Thread-safe.

    The audio callback writes; the app loop reads with latest().
    """

    def __init__(self, capacity: int, channels: int):
        if capacity < 1 or channels < 1:
            raise ValueError("capacity and channels must be at least 1")
        self._cap = int(capacity)
        self._data = np.zeros((self._cap, int(channels)), np.float32)
        self._total = 0
        self._lock = threading.Lock()

    def write(self, block: np.ndarray) -> None:
        """Append (n, channels) float32. A block longer than capacity keeps its newest part."""
        block = np.asarray(block, dtype=np.float32)
        if block.ndim != 2 or block.shape[1] != self._data.shape[1]:
            raise ValueError(f"expected shape (n, {self._data.shape[1]}), got {block.shape}")
        n = block.shape[0]
        if n == 0:
            return
        kept = block[-self._cap :]
        m = kept.shape[0]
        with self._lock:
            # Position of the first kept sample in the circular array.
            start = (self._total + n - m) % self._cap
            first = min(m, self._cap - start)
            self._data[start : start + first] = kept[:first]
            if first < m:
                self._data[: m - first] = kept[first:]
            self._total += n

    def latest(self, n: int) -> np.ndarray:
        """The newest n samples as a new (n, channels) float32 array, oldest first.

        Zero-padded at the start when fewer than n have been written.
        Raises ValueError if n > capacity.
        """
        if n > self._cap:
            raise ValueError(f"asked for {n} samples, capacity is {self._cap}")
        out = np.zeros((n, self._data.shape[1]), np.float32)
        with self._lock:
            have = min(n, self._total)
            if have:
                end = self._total % self._cap  # next write position
                idx = (np.arange(end - have, end)) % self._cap
                out[n - have :] = self._data[idx]
        return out

    @property
    def total(self) -> int:
        """Samples written since creation (counts overwritten ones too)."""
        with self._lock:
            return self._total


def _input_names(devices: list[dict]) -> str:
    names = [d["name"] for d in devices if d.get("max_input_channels", 0) > 0]
    return ", ".join(repr(n) for n in names) if names else "(none)"


def find_device(substring: str, devices: list[dict], min_channels: int = 4) -> int:
    """Index of the first input device whose name contains substring (case-insensitive).

    devices: the list sounddevice.query_devices() returns (dicts with "name" and
    "max_input_channels"). Only devices with at least min_channels inputs count.
    Raises LookupError whose message lists every input device name.
    """
    needle = substring.lower()
    for i, d in enumerate(devices):
        if d["max_input_channels"] >= min_channels and needle in d["name"].lower():
            return i
    raise LookupError(
        f"no input device with >= {min_channels} channels matches {substring!r}; "
        f"input devices: {_input_names(devices)}"
    )


class ArrayStream:
    """Live capture from one array into a RingBuffer.

    Opens a sounddevice.InputStream with the array's native dtype, all channels
    of len(cfg.mic_x), at `rate`; the callback converts with to_float (applying
    cfg.gain_db) and writes to self.buffer. Overflow is counted in self.overflows,
    never raised. Usable as a context manager (start on enter, stop on exit).
    Checked by hand on the Pi at Checkpoint B, not by tests.
    """

    def __init__(self, cfg: ArrayConfig, rate: int, capacity_s: float = 2.0):
        self.cfg = cfg
        self.rate = int(rate)
        self.channels = len(cfg.mic_x)
        self.buffer = RingBuffer(max(1, int(round(capacity_s * self.rate))), self.channels)
        self.overflows = 0
        self._stream = None

    def _callback(self, indata, frames, time_info, status) -> None:
        # Runs on PortAudio's thread: must not raise.
        if status.input_overflow:
            self.overflows += 1
        self.buffer.write(to_float(indata, self.cfg.dtype, self.cfg.gain_db))

    def start(self) -> None:
        if self._stream is not None:
            return
        import sounddevice as sd  # at call time: tests run without PortAudio

        device = find_device(self.cfg.device, sd.query_devices(), self.channels)
        self._stream = sd.InputStream(
            device=device,
            channels=self.channels,
            samplerate=self.rate,
            dtype=self.cfg.dtype,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is None:
            return
        stream, self._stream = self._stream, None
        stream.stop()
        stream.close()

    def latest(self, n: int) -> np.ndarray:
        return self.buffer.latest(n)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


def write_wav(path: str | Path, samples: np.ndarray, rate: int) -> None:
    """Write (n, C) float samples as 16-bit PCM WAV, clipping to [-1, 1)."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV as ((n, C) float32 in [-1, 1), rate). Mono gives C = 1."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        channels, rate = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
    return (pcm.astype(np.float32) / 32768.0), rate


def list_devices() -> str:
    """Human-readable list of input devices (index, name, channels, default rate). CLI use."""
    import sounddevice as sd  # at call time: tests run without PortAudio

    lines = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            lines.append(
                f"{i}: {d['name']} ({d['max_input_channels']} ch, {d['default_samplerate']:.0f} Hz)"
            )
    return "\n".join(lines) if lines else "no input devices"


def record(
    arrays: tuple[ArrayConfig, ...], rate: int, seconds: float, outdir: str | Path
) -> list[Path]:
    """Record every array at once for `seconds` into outdir/<name>.wav; return the paths.

    Used for clap calibration and for collecting classifier data.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    n = int(round(seconds * rate))
    streams = [ArrayStream(a, rate, capacity_s=seconds + 1.0) for a in arrays]
    paths: list[Path] = []
    try:
        for s in streams:
            s.start()
        time.sleep(seconds)
    finally:
        for s in streams:
            s.stop()
    for a, s in zip(arrays, streams, strict=True):
        p = out / f"{a.name}.wav"
        write_wav(p, s.latest(n), rate)
        paths.append(p)
    return paths
