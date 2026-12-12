"""HAL's voice on the PC. Run on the Windows machine (Python 3.14, standard library only).

Long-polls the Pi's GET /api/events over Tailscale; when the event "hal" arrives it
plays a WAV made once by render_hal_audio.py. The Pi starts the lights on the same
event, so voice and lights share one start. Never called by tests, except
fetch_event and listen with fakes; play_wav and main need Windows. Stubs for M14.

    python pc\\hal_voice.py --url http://smallpi:8437 --wav hal.wav
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

DEFAULT_URL = "http://smallpi:8437"  # the Pi on Tailscale (MagicDNS name)
POLL_TIMEOUT_S = 35.0  # a little over the Pi's 30 s long-poll
RETRY_S = 2.0  # wait after a failed poll


def fetch_event(
    base_url: str,
    after: int | None,
    timeout_s: float = POLL_TIMEOUT_S,
    opener: Callable = urllib.request.urlopen,
) -> tuple[str, int] | None:
    """One long-poll. GET {base_url}/api/events?after={after} (no query string
    when after is None; a trailing "/" on base_url is tolerated), calling
    opener(url, timeout=timeout_s) and using the result as a context manager with
    .status and .read(). 200: parse the JSON body {"event": name, "id": n} and
    return (name, n). 204: None. Network errors (OSError) are not caught here.
    """
    url = base_url.rstrip("/") + "/api/events"
    if after is not None:
        url += f"?after={after}"
    with opener(url, timeout=timeout_s) as resp:
        if resp.status != 200:
            return None
        doc = json.loads(resp.read())
    return str(doc["event"]), int(doc["id"])


def listen(
    poll: Callable[[int | None], tuple[str, int] | None],
    play: Callable[[], None],
    stop: Callable[[], bool] = lambda: False,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """The loop. `after` starts None. Until stop() is true (checked before each
    poll): ev = poll(after). An OSError from poll: sleep(RETRY_S) and go on (after
    unchanged). None: poll again. Otherwise after = the event's id, and if its
    name is "hal", play(). Returns how many times play() was called.
    """
    after: int | None = None
    played = 0
    while not stop():
        try:
            ev = poll(after)
        except OSError:
            sleep(RETRY_S)
            continue
        if ev is None:
            continue
        name, after = ev
        if name == "hal":
            play()
            played += 1
    return played


def play_wav(path: str) -> None:
    """Play a WAV file without blocking: winsound.PlaySound(path, SND_FILENAME |
    SND_ASYNC), imported inside (Windows only)."""
    import winsound  # Windows only

    winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)


def _play_aplay(path: str, device: str | None) -> None:
    """Linux (the Pi): start aplay without waiting. device is an ALSA name such
    as plughw:CARD=sndrpihifiberry,DEV=0 (the PiCar-X HAT speaker); None uses
    ALSA's default. A failed start is printed, never raised, so the loop lives."""
    import subprocess

    cmd = ["aplay", "-q", *(["-D", device] if device else []), path]
    try:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    except OSError as e:
        print(f"aplay failed: {e}", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    """CLI: --url (default DEFAULT_URL) and --wav (default hal.wav beside this
    file). Poll with fetch_event, play with play_wav, run until Ctrl-C (return
    0). A missing WAV file prints a hint to run render_hal_audio.py and returns 2.
    """
    parser = argparse.ArgumentParser(description="Play HAL's voice when the Pi says so.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--wav", default=str(Path(__file__).resolve().with_name("hal.wav")))
    parser.add_argument(
        "--device", default=None, help="ALSA device for aplay (Linux only; ignored on Windows)"
    )
    args = parser.parse_args(argv)
    if sys.platform == "win32":
        play = lambda: play_wav(args.wav)  # noqa: E731
    else:
        play = lambda: _play_aplay(args.wav, args.device)  # noqa: E731
    if not Path(args.wav).is_file():
        print(f"{args.wav} not found: run render_hal_audio.py first", file=sys.stderr)
        return 2
    print(f"listening to {args.url}, playing {args.wav}; Ctrl-C to stop")
    try:
        listen(
            lambda after: fetch_event(args.url, after),
            play,
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
