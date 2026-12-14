"""Room configuration loaded from TOML. Implemented in the frame (M0).

Units everywhere: metres, seconds, degrees, Hz. Room coordinates are a 2-D floor
plan, right-handed, angles counter-clockwise from +x (docs/DESIGN.md, "Frames").
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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
    doa_scale: measured sin(reported) / sin(true) for this array's bearings
        (scripts/doa-trial); doa.unsquash divides it back out. 1.0 = no correction.
    doa_fmax_hz: this array's own upper DoA frequency, or None for audio.doa_fmax_hz.
    """

    name: str
    device: str
    dtype: str
    mic_x: tuple[float, ...]
    position: tuple[float, float]
    facing_deg: float
    gain_db: float = 0.0
    doa_scale: float = 1.0
    doa_fmax_hz: float | None = None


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
    mac: the controller's hardware address ("20:9b:a9:8c:c5:1c"). When set, the
        host is looked up by it at startup (ledroom.netfind), so a new DHCP lease
        does not lose the strip; host is then only the fallback. "" means use host.
    """

    host: str
    mac: str = ""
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
    # A bar's full scale sits at most this far below the loudest bar's recent peak,
    # so overtones show at their real level instead of at full brightness.
    gate_cross_band_db: float = 12.0
    # A bar is full at its reference and dark this far below it. 12, not 30: on a
    # recorded orchestra (Hall of the Mountain King, Musopen) 30 dB lit 79% of LEDs
    # above half at all times, a static rainbow; 12 dB shows the notes.
    gate_range_db: float = 12.0
    # Music-bar brightness = level ** music_gamma before drawing (LED output is linear
    # in duty cycle, so a linear level looks washed out). Status reports linear levels.
    music_gamma: float = 2.0
    # A clap is an onset at least this flat AND at least clap_jump_db louder (block RMS)
    # than the loudest of the previous ~100 ms: the white flash fires and the music bars
    # hold ~120 ms. Other onsets (beats, speech) do nothing. Measured on the Pi
    # 2026-12-13, Kinect channel 0, quiet room: five real claps read flatness 0.20-0.45
    # on their onset frame and rose 26-53 dB; the idle room reads 0.29-0.36, flatter
    # than a clap, so the earlier flatness-only gate at 0.45 missed every clap. Speech
    # onsets read 0.01-0.10 and rose a few dB. unverified: claps over loud music.
    clap_flatness: float = 0.08
    clap_jump_db: float = 15.0
    # OnsetDetector threshold: flux must exceed this times its recent median. Was 2.0.
    onset_threshold: float = 3.0
    # > 0: the music bars use this many mel-spaced bands between the first and last of
    # band_edges_hz (music_edges), so the strip reads as a continuous frequency axis.
    # 0: band_edges_hz as given.
    music_bands: int = 40

    def music_edges(self) -> tuple[float, ...]:
        """Band edges the music bars use, Hz, ascending.

        music_bands > 0: music_bands + 1 edges evenly spaced on the mel scale
        (m = 2595 log10(1 + f / 700)) from band_edges_hz[0] to band_edges_hz[-1].
        Mel bands are about constant width below ~700 Hz and logarithmic above, so
        the lowest bands still span several FFT bins (about 45 Hz at 40 bands from
        80 Hz, against 15.6 Hz bins at 1024 samples and 16 kHz).
        """
        if self.music_bands <= 0:
            return self.band_edges_hz
        lo, hi = self.band_edges_hz[0], self.band_edges_hz[-1]
        m = np.linspace(
            2595 * np.log10(1 + lo / 700), 2595 * np.log10(1 + hi / 700), self.music_bands + 1
        )
        f = 700 * (10 ** (m / 2595) - 1)
        f[0], f[-1] = lo, hi  # exact ends despite rounding
        return tuple(float(x) for x in f)


@dataclass(frozen=True)
class ServiceConfig:
    """The running app and its HTTP API."""

    fps: float = 40.0
    api_host: str = "0.0.0.0"
    api_port: int = 8437
    mode: str = "music"


@dataclass(frozen=True)
class Config:
    """The whole room configuration: mic arrays, LED strip, audio and the other tables."""

    arrays: tuple[ArrayConfig, ...]
    leds: LedConfig
    audio: AudioConfig = field(default_factory=AudioConfig)
    service: ServiceConfig = field(default_factory=ServiceConfig)


def _tuple2(v, key: str) -> tuple[float, float]:
    if len(v) != 2:
        raise ValueError(f"{key}: expected [x, y], got {v!r}")
    return (float(v[0]), float(v[1]))


def _point(v, key: str, walls) -> tuple[float, float]:
    """An [x, y] entry: plain numbers, or (with a WallFrame) survey coordinates."""
    if len(v) != 2:
        raise ValueError(f"{key}: expected [x, y], got {v!r}")
    if walls is None:
        if any(isinstance(c, str) for c in v):
            raise ValueError(f"{key}: {v!r} has a string; set wall_frame = true to use them")
        return _tuple2(v, key)
    try:
        return walls.point(v[0], v[1])
    except ValueError as e:
        raise ValueError(f"{key}: {e}") from None


def parse_config(data: dict, walls=None) -> Config:
    """Build a Config from parsed TOML. Raises ValueError naming the bad key.

    ``walls`` is a ``survey.WallFrame``: with it, ``leds.path`` and ``array.position``
    entries may be survey coordinates ("MAX_X - 0.1") and are placed on the fitted wall lines,
    and an array's ``wall = "y=0"`` adds that wall's turn to its ``facing_deg``. ``load_config``
    passes it when room.toml sets ``wall_frame = true``.
    """
    arrays = []
    for i, a in enumerate(data.get("array", [])):
        key = f"array[{i}]"
        if "wall" in a and walls is None:
            raise ValueError(f"{key}.wall: needs wall_frame = true")
        try:
            facing = float(a["facing_deg"])
            if "wall" in a:
                facing += walls.turn_deg(str(a["wall"]))
            arr = ArrayConfig(
                name=str(a["name"]),
                device=str(a["device"]),
                dtype=str(a["dtype"]),
                mic_x=tuple(float(x) for x in a["mic_x"]),
                position=_point(a["position"], f"{key}.position", walls),
                facing_deg=facing,
                gain_db=float(a.get("gain_db", 0.0)),
                doa_scale=float(a.get("doa_scale", 1.0)),
                doa_fmax_hz=None if "doa_fmax_hz" not in a else float(a["doa_fmax_hz"]),
            )
        except KeyError as e:
            raise ValueError(f"{key}: missing {e.args[0]}") from None
        if not 0.0 < arr.doa_scale <= 2.0:
            raise ValueError(f"{key}.doa_scale: {arr.doa_scale} not in (0, 2]")
        if arr.dtype not in DTYPES:
            raise ValueError(f"{key}.dtype: {arr.dtype!r} not in {DTYPES}")
        if len(arr.mic_x) < 2:
            raise ValueError(f"{key}.mic_x: need at least 2 mics")
        arrays.append(arr)
    if "leds" not in data or "host" not in data["leds"]:
        raise ValueError("leds.host: missing")
    lv = dict(data["leds"])
    if "path" in lv:
        lv["path"] = tuple(_point(p, "leds.path", walls) for p in lv["path"])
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
    """Read and validate a TOML config file (see config/room.example.toml).

    With top-level ``wall_frame = true``, points go through the fitted wall lines of the
    ``markers.toml`` next to the file (see ``survey.WallFrame``).
    """
    path = Path(path)
    with open(path, "rb") as f:
        data = tomllib.load(f)
    walls = None
    if data.get("wall_frame"):
        from ledroom.survey import load_walls  # lazy: survey pulls in numpy

        mpath = path.parent / "markers.toml"
        try:
            walls = load_walls(mpath)
        except OSError as e:
            raise ValueError(f"wall_frame: cannot read {mpath}: {e.strerror}") from None
        if walls is None:
            raise ValueError(f"wall_frame: {mpath} has no [walls] table (rerun the survey)")
    return parse_config(data, walls)
