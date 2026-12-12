"""The running app: sources -> features/DoA/locate -> effect -> DDP.

State and MODES are frame (M0): the API (M7) is built against them in parallel.
"""

from __future__ import annotations

import signal
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import doa, effects, features, leds, locate
from .config import Config

MODES = ("music", "locate", "both", "markers", "off", "rainbow", "chase", "vu")

# Locate-mode colours: the spotlight and what it fades into, and the idle glow.
_SPOT_COLOR = (255, 200, 120)
_SPOT_BACKGROUND = (0, 0, 20)
_SPOT_WIDTH_M = 0.6
_IDLE_COLOR = (20, 40, 120)
_BOTH_SPECTRUM_SCALE = 0.3


@dataclass
class State:
    """Snapshot the app publishes once per frame; the API serves it as JSON.

    levels: per-band 0..1 after AGC. bearings: room-frame degrees per array
    name, None when that array has no confident estimate this frame.
    sharpness: per array name. position: room (x, y) metres or None.
    """

    mode: str = "music"
    fps: float = 0.0
    levels: list[float] = field(default_factory=list)
    onset: bool = False
    voice: bool = False
    bearings: dict[str, float | None] = field(default_factory=dict)
    sharpness: dict[str, float] = field(default_factory=dict)
    position: tuple[float, float] | None = None
    updated: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class Source:
    """Anything with latest(n) -> (n, M) float32 newest samples (an ArrayStream, a FileSource)."""

    def latest(self, n: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class FileSource(Source):
    """Replays an (n, M) recording as if live: latest(n) returns the n samples
    ending at the current play position, which advances with clock() - start
    and loops. clock defaults to time.monotonic; tests pass their own."""

    def __init__(self, samples: np.ndarray, rate: int, clock=time.monotonic):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.shape[0] == 0:
            raise ValueError("FileSource: empty recording")
        self._samples = samples
        self._rate = int(rate)
        self._clock = clock
        self._start = clock()

    def latest(self, n: int) -> np.ndarray:
        total = self._samples.shape[0]
        elapsed = max(self._clock() - self._start, 0.0)
        pos = int(np.floor(elapsed * self._rate + 1e-9)) % total
        idx = (pos - n + np.arange(n)) % total  # wraps both at the end and at the start
        return self._samples[idx]


class App:
    """One instance per process.

    sources: array name -> Source, one per cfg.arrays entry.
    sender: anything with send(rgb (N, 3) uint8).
    step(t) does one frame: music features from the first array's channel 0
    (latest cfg.audio.block samples); voice gate; DoA per array on the latest
    cfg.audio.doa_window samples when voice is detected; locate + Tracker;
    render the current mode; apply brightness and leds.limit_current; send;
    publish and return a new State. Only a bearing whose sharpness is at least
    min_sharpness counts. set_mode raises ValueError for a mode not in MODES.
    """

    def __init__(self, cfg: Config, sources: dict, sender, min_sharpness: float = 0.15):
        self.cfg = cfg
        self.sources = sources
        self.sender = sender
        self.min_sharpness = min_sharpness
        self._lock = threading.Lock()
        self._mode = "music"
        self.set_mode(cfg.service.mode)
        bands = len(cfg.audio.band_edges_hz) - 1
        self._agc = features.Agc(bands)
        self._onsets = features.OnsetDetector(cfg.audio.rate)
        self._floor = features.NoiseFloor()
        self._tracker = locate.Tracker()
        self._led_xy = self._load_led_xy(cfg)
        self._last_t: float | None = None
        self._state = State(mode=self._mode)

    @staticmethod
    def _load_led_xy(cfg: Config) -> np.ndarray:
        """Room (x, y) of every LED: calib.load_map(cfg.leds.map, count) when
        cfg.leds.map is set (a camera calibration, M11), else
        leds.led_positions(cfg.leds.path, cfg.leds.count)."""
        if cfg.leds.map:
            from . import calib

            return calib.load_map(cfg.leds.map, cfg.leds.count)
        return leds.led_positions(cfg.leds.path, cfg.leds.count)

    @property
    def led_xy(self) -> np.ndarray:
        """(count, 2) room metres of every LED, as the effects use them."""
        return self._led_xy

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        with self._lock:
            self._mode = mode

    @property
    def state(self) -> State:
        """The latest published State (thread-safe read)."""
        with self._lock:
            return self._state

    def step(self, t: float) -> State:
        cfg = self.cfg
        dt = 1.0 / cfg.service.fps if self._last_t is None else max(t - self._last_t, 1e-6)
        self._last_t = t
        with self._lock:
            mode = self._mode

        # Music features and the voice gate, from the first array's channel 0.
        first = next(iter(self.sources.values()))
        block = first.latest(cfg.audio.block)[:, 0]
        levels = self._agc.update(
            features.band_levels(block, cfg.audio.rate, cfg.audio.band_edges_hz), dt
        )
        strength, fired = self._onsets.update(block, t)
        floor_db = self._floor.update(features.rms_dbfs(block), dt)
        voice = features.is_voice(block, cfg.audio.rate, floor_db)

        # Bearings per array, only while someone is talking.
        bearings: dict[str, float | None] = {}
        sharp: dict[str, float] = {}
        for arr in cfg.arrays:
            bearings[arr.name], sharp[arr.name] = None, 0.0
            if not voice:
                continue
            frames = self.sources[arr.name].latest(cfg.audio.doa_window)
            b = doa.estimate_bearing(
                frames,
                arr.mic_x,
                cfg.audio.rate,
                cfg.audio.theta_step_deg,
                cfg.audio.doa_fmin_hz,
                cfg.audio.doa_fmax_hz,
            )
            sharp[arr.name] = b.sharpness
            if b.sharpness >= self.min_sharpness:
                bearings[arr.name] = locate.world_bearing(b.theta_deg, arr.facing_deg)

        used = [a for a in cfg.arrays if bearings[a.name] is not None]
        fix = locate.intersect([a.position for a in used], [bearings[a.name] for a in used])
        est = self._tracker.update(fix, t)
        position = None if est is None else (float(est[0]), float(est[1]))

        rgb = render(mode, t, levels, strength, position, self._led_xy)
        scaled = np.round(rgb.astype(np.float64) * min(max(cfg.leds.brightness, 0.0), 1.0))
        frame = leds.limit_current(
            scaled.astype(np.uint8),
            cfg.leds.max_current_a,
            cfg.leds.ma_per_channel,
            cfg.leds.idle_ma_per_led,
        )
        self.sender.send(frame)

        state = State(
            mode=mode,
            fps=1.0 / dt,
            levels=[float(v) for v in levels],
            onset=bool(fired),
            voice=bool(voice),
            bearings=bearings,
            sharpness=sharp,
            position=position,
            updated=t,
        )
        with self._lock:
            self._state = state
        return state

    def run(self, stop: threading.Event) -> None:
        """Call step at cfg.service.fps until stop is set; never raises on a late frame."""
        period = 1.0 / self.cfg.service.fps
        next_t = time.monotonic()
        last_error = -np.inf
        while not stop.is_set():
            now = time.monotonic()
            try:
                self.step(now)
            except Exception:  # keep the strip alive; report at most once a second
                if now - last_error >= 1.0:
                    last_error = now
                    traceback.print_exc(file=sys.stderr)
            next_t += period
            now = time.monotonic()
            if next_t < now:  # late: do not burst to catch up
                next_t = now
            stop.wait(next_t - now)


def _open_streams(cfg: Config):
    from .capture import ArrayStream

    return {a.name: ArrayStream(a, cfg.audio.rate) for a in cfg.arrays}


def run_doa_monitor(config_path: str) -> int:
    """`ledroom doa`: open every configured array live and print one line per second
    with each array's bearing and sharpness, until Ctrl-C. Returns the exit status."""
    from .config import load_config

    cfg = load_config(config_path)
    streams = _open_streams(cfg)
    try:
        for s in streams.values():
            s.start()
        while True:
            time.sleep(1.0)
            parts = []
            for a in cfg.arrays:
                b = doa.estimate_bearing(
                    streams[a.name].latest(cfg.audio.doa_window),
                    a.mic_x,
                    cfg.audio.rate,
                    cfg.audio.theta_step_deg,
                    cfg.audio.doa_fmin_hz,
                    cfg.audio.doa_fmax_hz,
                )
                world = locate.world_bearing(b.theta_deg, a.facing_deg)
                parts.append(
                    f"{a.name}: theta {b.theta_deg:+6.1f} world {world:+7.1f} "
                    f"sharp {b.sharpness:.2f}"
                )
            print(" | ".join(parts), flush=True)
    except KeyboardInterrupt:
        return 0
    except (LookupError, OSError) as e:
        print(f"ledroom doa: {e}", file=sys.stderr)
        return 1
    finally:
        for s in streams.values():
            s.stop()


def run_service(config_path: str, replay: str | None = None) -> int:
    """`ledroom run`: load the config, build the sources (live ArrayStreams, or a
    FileSource per <array name>.wav in `replay`), a DdpSender, the App and the HTTP
    API (api.make_server on cfg.service), then run until Ctrl-C or SIGTERM (systemd
    stops it that way) and shut everything down cleanly. Returns the exit status."""
    from .api import make_server
    from .capture import read_wav
    from .config import load_config
    from .ddp import DdpSender

    cfg = load_config(config_path)
    streams: dict = {}
    sender = None
    server = None
    stop = threading.Event()
    try:
        if replay is not None:
            sources = {}
            for a in cfg.arrays:
                samples, rate = read_wav(Path(replay) / f"{a.name}.wav")
                if rate != cfg.audio.rate:
                    raise ValueError(
                        f"{a.name}.wav is {rate} Hz, config audio.rate is {cfg.audio.rate}"
                    )
                if samples.shape[1] != len(a.mic_x):
                    raise ValueError(
                        f"{a.name}.wav has {samples.shape[1]} channels, expected {len(a.mic_x)}"
                    )
                sources[a.name] = FileSource(samples, rate)
        else:
            streams = _open_streams(cfg)
            for s in streams.values():
                s.start()
            sources = streams
        sender = DdpSender(cfg.leds.host, cfg.leds.port)
        app = App(cfg, sources, sender)
        server = make_server(
            cfg.service.api_host, cfg.service.api_port, cfg, lambda: app.state, app.set_mode
        )
    except (OSError, LookupError, ValueError) as e:
        print(f"ledroom run: {e}", file=sys.stderr)
        _shutdown(streams, sender, server, None, cfg)
        return 1

    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    loop = threading.Thread(target=app.run, args=(stop,))
    loop.start()
    try:
        while not stop.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        loop.join(timeout=5)
        _shutdown(streams, sender, server, server_thread, cfg)
    return 0


def _shutdown(streams, sender, server, server_thread, cfg: Config) -> None:
    """Stop the API, the audio and the strip, each even if an earlier one fails."""
    if server is not None:
        if server_thread is not None:
            server.shutdown()
        server.server_close()
    for s in streams.values():
        try:
            s.stop()
        except Exception:
            traceback.print_exc(file=sys.stderr)
    if sender is not None:
        try:
            sender.send(np.zeros((cfg.leds.count, 3), np.uint8))  # leave the strip dark
        except OSError:
            pass
        sender.close()


def render(mode: str, t: float, levels, onset_strength: float, position, led_xy) -> np.ndarray:
    """The frame for one mode, before brightness and current cap.

    music: effects.spectrum(levels) then effects.flash(onset_strength).
    locate: effects.spotlight on position (width 0.6 m, warm white on dim blue);
        effects.breathe when position is None.
    both: spectrum dimmed to 30%, with the spotlight added on top when located.
    markers: effects.markers. off: all zeros.
    rainbow: effects.rainbow(n, t). chase: effects.chase(n, t).
    vu: effects.vu(n, mean of levels), then effects.flash(onset_strength).
    """
    n = len(led_xy)
    if mode == "music":
        return effects.flash(effects.spectrum(levels, n), onset_strength)
    if mode == "locate":
        if position is None:
            return effects.breathe(n, t, _IDLE_COLOR)
        return effects.spotlight(led_xy, position, _SPOT_WIDTH_M, _SPOT_COLOR, _SPOT_BACKGROUND)
    if mode == "both":
        base = np.round(effects.spectrum(levels, n) * _BOTH_SPECTRUM_SCALE).astype(np.uint16)
        if position is not None:
            spot = effects.spotlight(led_xy, position, _SPOT_WIDTH_M, _SPOT_COLOR, (0, 0, 0))
            base = np.minimum(base + spot, 255)
        return base.astype(np.uint8)
    if mode == "markers":
        return effects.markers(n)
    if mode == "off":
        return np.zeros((n, 3), np.uint8)
    if mode == "rainbow":
        return effects.rainbow(n, t)
    if mode == "chase":
        return effects.chase(n, t)
    if mode == "vu":
        level = float(np.mean(levels)) if len(levels) else 0.0
        return effects.flash(effects.vu(n, level), onset_strength)
    raise ValueError(f"unknown mode {mode!r}")
