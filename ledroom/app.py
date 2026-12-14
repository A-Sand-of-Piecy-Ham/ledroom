"""The running app: sources -> features/DoA/locate -> effect -> DDP.

State and MODES are frame (M0): the API (M7) is built against them in parallel.
"""

from __future__ import annotations

import signal
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from . import doa, effects, features, leds, locate, peaks, pong, wave
from .config import Config

MODES = (
    "music",
    "locate",
    "both",
    "markers",
    "off",
    "rainbow",
    "chase",
    "vu",
    "hue",
    "hal",
    "pong",
    "wave",
    "bloom",
    "external",  # another program drives the strip: render is black, step sends nothing
)

# Locate-mode colours: the spotlight and what it fades into, and the idle glow.
_SPOT_COLOR = (255, 200, 120)
_SPOT_BACKGROUND = (0, 0, 0)  # was (0, 0, 20): 300 dim-blue LEDs read as "all on" (2026-12-13)
_SPOT_WIDTH_M = 0.6
_IDLE_COLOR = (20, 40, 120)
_BOTH_SPECTRUM_SCALE = 0.3


_FLASH_DURATION_S = 0.05  # a blink: about two frames at 40 fps
_CLAP_HOLD_S = 0.12  # a clap (flat-spectrum onset) freezes the music bars this long
_CLAP_LOOKBACK = 4  # steps (~100 ms at 40 fps) a clap's level jump is measured against
_FLATNESS_WINDOW_S = 2.0  # State.flatness_peak looks back this far


def _flash_envelope(strength: float, t_onset: float, t: float) -> float:
    """Onset blink alpha at time t: clip(strength, 0, 1) for an onset younger than
    _FLASH_DURATION_S, else 0 (a hard blink, no decay)."""
    if t < t_onset or t - t_onset >= _FLASH_DURATION_S:
        return 0.0
    return min(max(float(strength), 0.0), 1.0)


def _composite(layers: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Apply (layer_rgb, alpha) pairs in order, each replacing toward its colour:
    out = out * (1 - alpha) + layer * alpha. The first layer is the base. Later
    layers (flash, HAL, game overlays) sit on top and dominate lit pixels."""
    out = np.asarray(layers[0][0], dtype=np.float64)
    for rgb, alpha in layers[1:]:
        a = min(max(float(alpha), 0.0), 1.0)
        out = out * (1.0 - a) + np.asarray(rgb, dtype=np.float64) * a
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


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
    flatness: float = 0.0  # NoiseGate spectral flatness of the latest block (live gate tuning)
    band_db: list[float] = field(default_factory=list)  # raw per-band dB, before the gate
    peaks: list[list[float]] = field(default_factory=list)  # tonal tracks [[hz, level 0..1], ...]
    flatness_peak: float = (
        0.0  # max block flatness over the last 2 s (read it to tune CLAP_FLATNESS)
    )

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

    Extension D (frame seams; each hook is reached only when its feature is on,
    so the earlier suites never reach a stub):
    - hue (M12): in mode "hue", `_hue_inputs(block, t)` supplies render's
      centroid_hz and t_since_onset.
    - HAL (M13): `trigger_hal()` starts the gag; while a trigger is active step
      calls `_hal_tick(t)` first, and passes the result to render as hal_t.
    - voice (M14): when `voice` is a PhraseSpotter, step calls `_feed_voice(t)`.
    - pong (M15): in mode "pong", step calls `_pong_tick(t, dt)` and passes the
      PongState to render as pong_state.
    clock is the clock trigger_hal reads (step's t comes from the caller and must
    be on the same clock; run() uses time.monotonic, the default).
    events: None or an EventLog (anything with publish(name)); trigger_hal
    publishes "hal" to it. voice_array: the array whose channel 0 feeds `voice`
    (the PS3 Eye, "eye"; the first array when no array has that name).
    depth_factory: None or a callable returning an object with read() and
    close() (kinect.DepthSource); called the first time mode "pong" runs.
    """

    def __init__(
        self,
        cfg: Config,
        sources: dict,
        sender,
        min_sharpness: float = 0.15,
        *,
        clock=time.monotonic,
        events=None,
        voice=None,
        voice_array: str = "eye",
        depth_factory=None,
    ):
        self.cfg = cfg
        self.sources = sources
        self.sender = sender
        self.min_sharpness = min_sharpness
        self._clock = clock
        self.events = events
        self.voice = voice
        self._voice_array = voice_array
        self._depth_factory = depth_factory
        self._depth = None  # opened by M15 on first use
        self._last_onset_t = -np.inf  # t of the latest onset, for hue's ripple
        self._flash_strength = 0.0  # strength of the latest onset, for the flash envelope
        self._hal_start: float | None = None  # clock() at trigger; None = not active
        self._hal_prev_mode = "music"
        self._voice_last_t: float | None = None  # t of the last _feed_voice call
        self._pong: pong.PongState | None = None
        self._pong_prev_depth = None
        self._wave: wave.WaveField | None = None  # created on first use in wave mode
        self._bloom: wave.BloomField | None = None  # created on first use in bloom mode
        self._swing_left = pong.SwingDetector()
        self._swing_right = pong.SwingDetector()
        self._lock = threading.Lock()
        self._mode = "music"
        self.set_mode(cfg.service.mode)
        a = cfg.audio
        self._edges = a.music_edges()
        bands = len(self._edges) - 1
        self._gate = features.NoiseGate(
            bands,
            a.rate,
            self._edges,
            margin_db=a.gate_margin_db,
            min_span_db=a.gate_min_span_db,
            bg_rise_db_per_s=a.gate_bg_rise_db_per_s,
            flat_threshold=a.gate_flat_threshold,
            flat_ramp=a.gate_flat_ramp,
            attack_s=a.gate_attack_s,
            release_s=a.gate_release_s,
            bg_smooth_s=a.gate_bg_smooth_s,
            cross_band_db=a.gate_cross_band_db,
            range_db=a.gate_range_db,
        )
        self._onsets = features.OnsetDetector(cfg.audio.rate, threshold=a.onset_threshold)
        self._peaks = peaks.PeakDetector(cfg.audio.rate, cfg.audio.block)
        self._flat_hist: deque[tuple[float, float]] = deque()  # (t, block flatness), last 2 s
        # Block level (dBFS) of the previous _CLAP_LOOKBACK steps, for the clap's level jump.
        self._recent_db: deque[float] = deque(maxlen=_CLAP_LOOKBACK)
        self._hold_until = -np.inf  # music bars frozen at _held_levels until this t (clap)
        self._held_levels = np.zeros(bands)
        self._prev_levels = np.zeros(bands)  # levels the bars showed on the previous step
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
        # A HAL sequence that has run its course restores the earlier mode here,
        # before the mode is read.
        hal_t = None
        if self._hal_start is not None:
            hal_t = self._hal_tick(t)  # M13
        with self._lock:
            mode = self._mode

        # Music features and the voice gate, from the first array's channel 0.
        first = next(iter(self.sources.values()))
        block = first.latest(cfg.audio.block)[:, 0]
        band_db = features.band_levels(block, cfg.audio.rate, self._edges)
        levels = self._gate.update(block, band_db, dt)
        found = self._peaks.update(block, dt)
        flat = float(self._gate.flatness)
        self._flat_hist.append((t, flat))
        while self._flat_hist[0][0] < t - _FLATNESS_WINDOW_S:
            self._flat_hist.popleft()
        block_db = features.rms_dbfs(block)
        floor_db = self._floor.update(block_db, dt)
        strength, fired = self._onsets.update(block, t)
        if not self._gate.onset_ok(block_db, floor_db):
            strength, fired = 0.0, False
        # Only a clap-like onset flashes; it also holds the bars, so a clap is not drawn
        # as a burst on every band. Beats and speech show in the bars alone (owner
        # 2026-12-13: the flash fired on everything). A clap is a sudden jump in level
        # that is not tonal: flatness alone cannot tell it, since room hiss is flatter.
        jump_db = block_db - max(self._recent_db, default=block_db)
        self._recent_db.append(block_db)
        if fired and flat >= cfg.audio.clap_flatness and jump_db >= cfg.audio.clap_jump_db:
            self._last_onset_t = t
            self._flash_strength = strength
            self._hold_until = t + _CLAP_HOLD_S
            self._held_levels = self._prev_levels.copy()
        if t < self._hold_until:
            levels = self._held_levels
        self._prev_levels = np.asarray(levels, dtype=float)
        extra: dict = {"hal_t": hal_t}
        # Hue (M12) and pong (M15) are unbuilt: their ticks raise, and render then
        # draws _unbuilt. Catching it keeps the service alive if one is selected.
        try:
            if mode == "hue":
                extra.update(self._hue_inputs(block, t))  # M12
            if mode == "pong":
                extra["pong_state"] = self._pong_tick(t, dt)  # M15
        except NotImplementedError:
            pass
        if mode == "wave":
            if self._wave is None:
                self._wave = wave.WaveField(cfg.leds.count)
            self._wave.step(dt, found)
            extra["wave_field"] = self._wave
        if mode == "bloom":
            if self._bloom is None:
                self._bloom = wave.BloomField(cfg.leds.count)
            self._bloom.step(dt, found)
            extra["wave_field"] = self._bloom
        if self.voice is not None:
            self._feed_voice(t)  # M14
        voice = features.is_voice(block, cfg.audio.rate, floor_db)

        # Bearings per array, only while someone is talking.
        bearings: dict[str, float | None] = {}
        sharp: dict[str, float] = {}
        for arr in cfg.arrays:
            bearings[arr.name], sharp[arr.name] = None, 0.0
            if not voice:
                continue
            frames = self.sources[arr.name].latest(cfg.audio.doa_window)
            b = _array_bearing(cfg, arr, frames)
            sharp[arr.name] = b.sharpness
            if b.sharpness >= self.min_sharpness:
                bearings[arr.name] = locate.world_bearing(b.theta_deg, arr.facing_deg)

        used = [a for a in cfg.arrays if bearings[a.name] is not None]
        fix = locate.intersect([a.position for a in used], [bearings[a.name] for a in used])
        est = self._tracker.update(fix, t)
        position = None if est is None else (float(est[0]), float(est[1]))

        # Onset strength 0 here: the flash is its own layer, decaying over several frames.
        # The gamma shapes brightness only; status still reports the linear levels.
        shown = np.asarray(levels, dtype=float) ** cfg.audio.music_gamma
        base = render(mode, t, shown, 0.0, position, self._led_xy, **extra)
        layers: list[tuple[np.ndarray, float]] = [(base, 1.0)]
        if mode in ("music", "vu", "wave", "bloom"):
            env = _flash_envelope(self._flash_strength, self._last_onset_t, t)
            if env > 0.0:
                layers.append((np.full_like(base, 255), env))
        rgb = _composite(layers)
        scaled = np.round(rgb.astype(np.float64) * min(max(cfg.leds.brightness, 0.0), 1.0))
        frame = leds.limit_current(
            scaled.astype(np.uint8),
            cfg.leds.max_current_a,
            cfg.leds.ma_per_channel,
            cfg.leds.idle_ma_per_led,
        )
        if mode != "external":  # M17: another program owns the strip, so no flicker from us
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
            flatness=flat,
            band_db=[float(v) for v in band_db],
            peaks=[[float(p.freq_hz), float(p.level)] for p in found],
            flatness_peak=max(f for _, f in self._flat_hist),
        )
        with self._lock:
            self._state = state
        return state

    # --- Extension D hooks. Private ones need no log row; trigger_hal and close are public. ---

    def _hue_inputs(self, block: np.ndarray, t: float) -> dict:
        """M12. render's hue keywords for this frame: {"centroid_hz":
        features.spectral_centroid(block, cfg.audio.rate), "t_since_onset":
        t - the time of the latest onset (large when there has been none)}."""
        raise NotImplementedError("M12: App._hue_inputs")

    def trigger_hal(self) -> None:
        """M13. Start the HAL gag now. Safe from any thread (the API thread calls it).

        Under the lock: if no sequence is active, remember the current mode as
        the one to restore; set the start to self._clock(); set the mode to
        "hal". A trigger while one is active restarts the timeline but keeps the
        first remembered mode (never restore to "hal"). Then, if self.events is
        not None, self.events.publish("hal") (outside the lock). Returns None.
        """
        with self._lock:
            if self._hal_start is None:
                self._hal_prev_mode = self._mode
            self._hal_start = self._clock()
            self._mode = "hal"
        if self.events is not None:
            self.events.publish("hal")

    def _hal_tick(self, t: float) -> float | None:
        """M13. Called by step only while a trigger is active. elapsed = t -
        the start. If elapsed < effects.HAL_TOTAL_S return max(elapsed, 0.0).
        Otherwise the sequence is over: restore the remembered mode (set_mode),
        clear the start and return None, so that this very frame already renders
        the restored mode."""
        with self._lock:
            start = self._hal_start
            prev = self._hal_prev_mode
            if start is None:
                return None
            elapsed = t - start
            if elapsed < effects.HAL_TOTAL_S:
                return max(elapsed, 0.0)
            self._hal_start = None
        self.set_mode(prev)
        return None

    def _feed_voice(self, t: float) -> None:
        """M14. Give the voice spotter (PhraseSpotter or CommandSpotter) the audio that
        arrived since the previous call (never the same sample twice, so Vosk hears a
        continuous stream).

        src = sources[voice_array], or the first source when there is none of
        that name. n = round((t - previous call's t) * cfg.audio.rate), clipped
        to 0..cfg.audio.rate (one second) and 0 on the first call; take
        src.latest(n)[:, 0] (nothing when n == 0), convert to int16
        (clip(x, -1, 1) * 32767), and pass it to self.voice.feed. When that
        returns True or "hal" call self.trigger_hal(); when it returns a name in MODES
        call self.set_mode(name). An exception from feed is printed
        to stderr once a second at most and swallowed (the strip stays alive).
        """
        prev, self._voice_last_t = self._voice_last_t, t
        rate = self.cfg.audio.rate
        n = 0 if prev is None else min(max(round((t - prev) * rate), 0), rate)
        if n == 0:
            return
        src = self.sources.get(self._voice_array) or next(iter(self.sources.values()))
        try:
            x = np.asarray(src.latest(n))[:, 0]
            pcm = np.rint(np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)
            heard = self.voice.feed(pcm)
        except Exception:  # the strip must stay alive whatever the recognizer does
            last = getattr(self, "_voice_err_t", None)
            if last is None or t - last >= 1.0:
                self._voice_err_t = t
                traceback.print_exc(file=sys.stderr)
            return
        if heard is True or heard == "hal":
            self.trigger_hal()
        elif isinstance(heard, str) and heard in MODES:
            self.set_mode(heard)

    def _pong_tick(self, t: float, dt: float) -> pong.PongState:
        """M15. One game frame; returns the state for render. On the first call in
        pong mode (self._pong is None) start pong.new_game(cfg.leds.count).

        Swings: if self._depth is None and self._depth_factory is set, call it
        once (OSError or RuntimeError: print to stderr once, set the factory to
        None and play without swings). With a depth source: depth = read(); with
        a previous frame, left/right energy = pong.swing_energy(prev, depth,
        mask) over pong.zone_masks(depth.shape); swing = the matching
        SwingDetector.update(energy). The first frame has no previous: no swing.
        Then self._pong = pong.step(self._pong, dt, swing_left, swing_right,
        cfg.leds.count) and return it.
        """
        raise NotImplementedError("M15: App._pong_tick")

    def close(self) -> None:
        """M15. Release the depth source if one was opened (close()), then forget it."""
        raise NotImplementedError("M15: App.close")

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


def _apply_camera_poses(cfg, config_path: str, log=None):
    """cfg with each array's position and facing_deg taken from the camera pose file
    <config dir>/cameras/<array name>_pose.json ("room_toml" block, written by
    `camera-live --mode pose --write`) when that file exists; room.toml otherwise.
    A file that cannot be read is skipped with a warning."""
    import dataclasses
    import json

    log = log or (lambda m: print(m, file=sys.stderr))
    cams = Path(config_path).resolve().parent / "cameras"
    arrays = []
    for a in cfg.arrays:
        path = cams / f"{a.name}_pose.json"
        if path.is_file():
            try:
                rt = json.loads(path.read_text())["room_toml"]
                pos = tuple(float(v) for v in rt["position"])[:2]
                a = dataclasses.replace(a, position=pos, facing_deg=float(rt["facing_deg"]))
                log(f"ledroom: array {a.name} at {pos}, facing {a.facing_deg} (from {path.name})")
            except (OSError, ValueError, KeyError, TypeError) as e:
                log(f"ledroom: ignoring {path}: {type(e).__name__}: {e}")
        arrays.append(a)
    return dataclasses.replace(cfg, arrays=tuple(arrays))


def run_doa_monitor(config_path: str) -> int:
    """`ledroom doa`: open every configured array live and print one line per second
    with each array's bearing and sharpness, until Ctrl-C. Returns the exit status."""
    from .config import load_config

    cfg = _apply_camera_poses(load_config(config_path), config_path)
    streams = _open_streams(cfg)
    try:
        for s in streams.values():
            s.start()
        while True:
            time.sleep(1.0)
            parts = []
            for a in cfg.arrays:
                b = _array_bearing(cfg, a, streams[a.name].latest(cfg.audio.doa_window))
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


def _voice_settings(config_path: str) -> tuple[str, str]:
    """(model_dir, array) from the optional `[voice]` table of the config file
    (keys `model_dir`, `array`; defaults below). A relative model_dir is taken
    from the repo root. Read apart from load_config so Config stays unchanged."""
    import tomllib

    with open(config_path, "rb") as f:
        v = tomllib.load(f).get("voice", {})
    model_dir = Path(str(v.get("model_dir", "models/vosk-model-small-en-us-0.15")))
    if not model_dir.is_absolute():
        model_dir = Path(__file__).resolve().parent.parent / model_dir
    return str(model_dir), str(v.get("array", "eye"))


def _build_voice(config_path: str, rate: int, log=None):
    """A CommandSpotter (HAL phrase plus mode commands), or None when the model dir is
    absent or vosk/model load fails (a warning goes to stderr). Voice must never stop
    the lights."""
    log = log or (lambda m: print(m, file=sys.stderr))
    try:
        model_dir, _ = _voice_settings(config_path)
        if not Path(model_dir).is_dir():
            log(f"ledroom run: voice off, no model at {model_dir}")
            return None
        from .voice import CommandSpotter

        return CommandSpotter(model_dir, rate=rate)
    except Exception as e:  # vosk missing, bad model, bad [voice] table
        log(f"ledroom run: voice off ({type(e).__name__}: {e})")
        return None


def run_service(config_path: str, replay: str | None = None) -> int:
    """`ledroom run`: load the config, build the sources (live ArrayStreams, or a
    FileSource per <array name>.wav in `replay`), a DdpSender, the App and the HTTP
    API (api.make_server on cfg.service), then run until Ctrl-C or SIGTERM (systemd
    stops it that way) and shut everything down cleanly. Returns the exit status."""
    from .api import make_server
    from .capture import read_wav
    from .config import load_config
    from .ddp import DdpSender

    cfg = _apply_camera_poses(load_config(config_path), config_path)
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
        from .netfind import led_host

        sender = DdpSender(led_host(cfg), cfg.leds.port)
        from .voice import EventLog

        events = EventLog()
        voice = _build_voice(config_path, cfg.audio.rate)
        try:
            voice_array = _voice_settings(config_path)[1]
        except Exception:
            voice_array = "eye"
        app = App(cfg, sources, sender, events=events, voice=voice, voice_array=voice_array)
        server = make_server(
            cfg.service.api_host,
            cfg.service.api_port,
            cfg,
            lambda: app.state,
            app.set_mode,
            trigger_hal=app.trigger_hal,
            events=events,
            led_xy=app.led_xy,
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


def _unbuilt(n: int) -> np.ndarray:
    """Black frame standing in for a mode whose milestone is not built yet, so
    that every mode in MODES renders (the M6 suite loops over them). Each
    milestone replaces its call with the real effect; none may be left."""
    return np.zeros((n, 3), np.uint8)


def _array_bearing(cfg: Config, arr, frames) -> doa.Bearing:
    """doa.estimate_bearing with the array's own fmax and doa_scale correction."""
    fmax = cfg.audio.doa_fmax_hz if arr.doa_fmax_hz is None else arr.doa_fmax_hz
    b = doa.estimate_bearing(
        frames, arr.mic_x, cfg.audio.rate, cfg.audio.theta_step_deg, cfg.audio.doa_fmin_hz, fmax
    )
    return replace(b, theta_deg=doa.unsquash(b.theta_deg, arr.doa_scale))


def _nearest_led(led_xy: np.ndarray, position) -> tuple[float, float]:
    """The LED closest to a room point. The strip runs along the walls, so a talker
    mid-room is 1.5 m or more from every LED and a spotlight centred on them would
    light nothing past a few percent; centring it on the nearest LED lights the
    wall beside them at full colour."""
    xy = np.asarray(led_xy, dtype=float)
    i = int(np.argmin(np.sum((xy - np.asarray(position, dtype=float)) ** 2, axis=1)))
    return float(xy[i, 0]), float(xy[i, 1])


def render(
    mode: str,
    t: float,
    levels,
    onset_strength: float,
    position,
    led_xy,
    *,
    centroid_hz: float = 0.0,
    t_since_onset: float = 1e9,
    hal_t: float | None = None,
    pong_state: pong.PongState | None = None,
    wave_field: wave.WaveField | wave.BloomField | None = None,
) -> np.ndarray:
    """The frame for one mode, before brightness and current cap.

    The keyword-only arguments carry per-mode state that step owns; the
    defaults make every mode renderable from the six positional ones.
    hue (M12): effects.hue_wash(n, centroid_hz, mean of levels, t_since_onset).
    hal (M13): hal_t is None -> effects.hal_eye(n, t); else effects.hal_frame(n,
        hal_t), or black if that returns None.
    pong (M15): pong.render_pong(pong_state or pong.new_game(n), n).
    Until those milestones land these three modes render black (_unbuilt).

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
        return effects.flash(effects.spectrum_smooth(levels, n), onset_strength)
    if mode == "locate":
        if position is None:
            return effects.breathe(n, t, _IDLE_COLOR)
        return effects.spotlight(
            led_xy, _nearest_led(led_xy, position), _SPOT_WIDTH_M, _SPOT_COLOR, _SPOT_BACKGROUND
        )
    if mode == "both":
        base = np.round(effects.spectrum_smooth(levels, n) * _BOTH_SPECTRUM_SCALE).astype(np.uint16)
        if position is not None:
            spot = effects.spotlight(
                led_xy, _nearest_led(led_xy, position), _SPOT_WIDTH_M, _SPOT_COLOR, (0, 0, 0)
            )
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
    if mode == "hue":
        return _unbuilt(n)  # M12
    if mode == "hal":
        if hal_t is None:
            return effects.hal_eye(n, t)
        frame = effects.hal_frame(n, hal_t)
        return np.zeros((n, 3), np.uint8) if frame is None else frame
    if mode == "pong":
        return _unbuilt(n)  # M15
    if mode in ("wave", "bloom"):
        # wave_field (WaveField or BloomField) is stepped by App.step; None is black.
        return np.zeros((n, 3), np.uint8) if wave_field is None else wave_field.render()
    if mode == "external":
        return np.zeros((n, 3), np.uint8)  # M17: never sent; another program drives the strip
    raise ValueError(f"unknown mode {mode!r}")
