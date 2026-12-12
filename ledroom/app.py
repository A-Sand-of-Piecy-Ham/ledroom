"""The running app: sources -> features/DoA/locate -> effect -> DDP. Stubs for M6.

State and MODES are frame (M0): the API (M7) is built against them in parallel.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .config import Config

MODES = ("music", "locate", "both", "markers", "off")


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
        raise NotImplementedError("M6: FileSource.__init__")

    def latest(self, n: int) -> np.ndarray:
        raise NotImplementedError("M6: FileSource.latest")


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
        raise NotImplementedError("M6: App.__init__")

    def set_mode(self, mode: str) -> None:
        raise NotImplementedError("M6: App.set_mode")

    @property
    def state(self) -> State:
        """The latest published State (thread-safe read)."""
        raise NotImplementedError("M6: App.state")

    def step(self, t: float) -> State:
        raise NotImplementedError("M6: App.step")

    def run(self, stop: threading.Event) -> None:
        """Call step at cfg.service.fps until stop is set; never raises on a late frame."""
        raise NotImplementedError("M6: App.run")


def run_doa_monitor(config_path: str) -> int:
    """`ledroom doa`: open every configured array live and print one line per second
    with each array's bearing and sharpness, until Ctrl-C. Returns the exit status."""
    raise NotImplementedError("M6: run_doa_monitor")


def run_service(config_path: str, replay: str | None = None) -> int:
    """`ledroom run`: load the config, build the sources (live ArrayStreams, or a
    FileSource per <array name>.wav in `replay`), a DdpSender, the App and the HTTP
    API (api.make_server on cfg.service), then run until Ctrl-C or SIGTERM (systemd
    stops it that way) and shut everything down cleanly. Returns the exit status."""
    raise NotImplementedError("M6: run_service")


def render(mode: str, t: float, levels, onset_strength: float, position, led_xy) -> np.ndarray:
    """The frame for one mode, before brightness and current cap.

    music: effects.spectrum(levels) then effects.flash(onset_strength).
    locate: effects.spotlight on position (width 0.6 m, warm white on dim blue);
        effects.breathe when position is None.
    both: spectrum dimmed to 30%, with the spotlight added on top when located.
    markers: effects.markers. off: all zeros.
    """
    raise NotImplementedError("M6: render")
