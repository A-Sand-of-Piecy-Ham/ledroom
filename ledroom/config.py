"""Room configuration loaded from TOML. Implemented in the frame (M0).

Units everywhere: metres, seconds, degrees, Hz. Room coordinates are a 2-D floor
plan, right-handed, angles counter-clockwise from +x (docs/DESIGN.md, "Frames").
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DTYPES = ("int16", "int32")


@dataclass(frozen=True)
class ArrayConfig:
    """One microphone array.

    name: label used in logs and the API, e.g. "kinect".
    device: case-insensitive substring of the PortAudio input device name.
    dtype: the device's native sample format, one of DTYPES.
    mic_x: position of each channel's mic along the array axis, metres, in ALSA
        channel order. Centred so that sum(mic_x) is about 0.
    position: (x, y) of the array centre in room coordinates, metres.
    facing_deg: room-frame direction the array hears (its broadside, away from
        the wall it is mounted on). Its +mic_x axis points to facing_deg - 90.
    gain_db: software gain applied when samples are converted to float.
    """

    name: str
    device: str
    dtype: str
    mic_x: tuple[float, ...]
    position: tuple[float, float]
    facing_deg: float
    gain_db: float = 0.0


@dataclass(frozen=True)
class LedConfig:
    """The strip and the WLED controller that drives it.

    path: room-coordinate polyline the strip is laid along; LED 0 sits at
        path[0] and the last LED at path[-1].
    max_current_a: software cap on estimated strip current (WLED's own ABL is a
        second, independent limit).
    ma_per_channel: estimated current of one colour channel at 255, milliamps.
    idle_ma_per_led: estimated quiescent current of one dark LED, milliamps.
    brightness: global scale 0..1 applied before the current cap.
    map: path of an LED map written by `ledroom calibrate` (M11), relative to
        the working directory; when set, App takes LED positions from it
        instead of spacing them evenly along path. "" means no map.
    """

    host: str
    port: int = 4048
    count: int = 300
    path: tuple[tuple[float, float], ...] = ((0.0, 0.0), (5.0, 0.0))
    max_current_a: float = 7.0
    ma_per_channel: float = 20.0
    idle_ma_per_led: float = 1.0
    brightness: float = 1.0
    map: str = ""


@dataclass(frozen=True)
class AudioConfig:
    """Analysis settings shared by features and DoA.

    rate: sample rate of every array, Hz (both arrays run natively at 16 kHz).
    block: samples per analysis frame for music features.
    doa_window: samples per DoA estimate.
    band_edges_hz: edges of the music bands, ascending; len - 1 bands.
    doa_fmin_hz, doa_fmax_hz: frequency range SRP-PHAT sums over.
    theta_step_deg: bearing grid step for SRP-PHAT.
    """

    rate: int = 16000
    block: int = 1024
    doa_window: int = 2048
    band_edges_hz: tuple[float, ...] = (40, 120, 250, 500, 1000, 2000, 4000, 7900)
    doa_fmin_hz: float = 300.0
    doa_fmax_hz: float = 4000.0
    theta_step_deg: float = 1.0
    # Noise gate for the music bars (features.NoiseGate); see its docstring.
    gate_margin_db: float = 6.0
    gate_min_span_db: float = 20.0
    gate_bg_rise_db_per_s: float = 1.0
    gate_flat_threshold: float = 0.4
    gate_flat_ramp: float = 0.1
    gate_attack_s: float = 0.03
    gate_release_s: float = 0.15
    gate_bg_smooth_s: float = 0.5
    # An onset whose block is at least this flat is a clap: the music bars hold ~120 ms.
    clap_flatness: float = 0.35


@dataclass(frozen=True)
class ServiceConfig:
    """The running app and its HTTP API."""

    fps: float = 40.0
    api_host: str = "0.0.0.0"
    api_port: int = 8437
    mode: str = "music"


@dataclass(frozen=True)
class Config:
    arrays: tuple[ArrayConfig, ...]
    leds: LedConfig
    audio: AudioConfig = field(default_factory=AudioConfig)
    service: ServiceConfig = field(default_factory=ServiceConfig)


def _tuple2(v, key: str) -> tuple[float, float]:
    if len(v) != 2:
        raise ValueError(f"{key}: expected [x, y], got {v!r}")
    return (float(v[0]), float(v[1]))


def parse_config(data: dict) -> Config:
    """Build a Config from parsed TOML. Raises ValueError naming the bad key."""
    arrays = []
    for i, a in enumerate(data.get("array", [])):
        key = f"array[{i}]"
        try:
            arr = ArrayConfig(
                name=str(a["name"]),
                device=str(a["device"]),
                dtype=str(a["dtype"]),
                mic_x=tuple(float(x) for x in a["mic_x"]),
                position=_tuple2(a["position"], f"{key}.position"),
                facing_deg=float(a["facing_deg"]),
                gain_db=float(a.get("gain_db", 0.0)),
            )
        except KeyError as e:
            raise ValueError(f"{key}: missing {e.args[0]}") from None
        if arr.dtype not in DTYPES:
            raise ValueError(f"{key}.dtype: {arr.dtype!r} not in {DTYPES}")
        if len(arr.mic_x) < 2:
            raise ValueError(f"{key}.mic_x: need at least 2 mics")
        arrays.append(arr)
    if "leds" not in data or "host" not in data["leds"]:
        raise ValueError("leds.host: missing")
    lv = dict(data["leds"])
    if "path" in lv:
        lv["path"] = tuple(_tuple2(p, "leds.path") for p in lv["path"])
    leds = LedConfig(**lv)
    if leds.count <= 0:
        raise ValueError("leds.count: must be positive")
    if len(leds.path) < 2:
        raise ValueError("leds.path: need at least 2 points")
    av = dict(data.get("audio", {}))
    if "band_edges_hz" in av:
        av["band_edges_hz"] = tuple(float(x) for x in av["band_edges_hz"])
    audio = AudioConfig(**av)
    service = ServiceConfig(**data.get("service", {}))
    return Config(arrays=tuple(arrays), leds=leds, audio=audio, service=service)


def load_config(path: str | Path) -> Config:
    """Read and validate a TOML config file (see config/room.example.toml)."""
    with open(path, "rb") as f:
        return parse_config(tomllib.load(f))
