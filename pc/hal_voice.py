"""HAL's voice on the PC. Run on the Windows machine (Python 3.14, standard library only).

Long-polls the Pi's GET /api/events over Tailscale; when the event "hal" arrives it
plays a WAV made once by render_hal_audio.py. The Pi starts the lights on the same
event, so voice and lights share one start. Never called by tests, except
fetch_event and listen with fakes; play_wav and main need Windows. Stubs for M14.

    python pc\\hal_voice.py --url http://smallpi:8437 --wav hal.wav
"""

from __future__ import annotations

import time
import urllib.request
from collections.abc import Callable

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
    raise NotImplementedError("M14: fetch_event")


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
    raise NotImplementedError("M14: listen")


def play_wav(path: str) -> None:
    """Play a WAV file without blocking: winsound.PlaySound(path, SND_FILENAME |
    SND_ASYNC), imported inside (Windows only)."""
    raise NotImplementedError("M14: play_wav")


def main(argv: list[str] | None = None) -> int:
    """CLI: --url (default DEFAULT_URL) and --wav (default hal.wav beside this
    file). Poll with fetch_event, play with play_wav, run until Ctrl-C (return
    0). A missing WAV file prints a hint to run render_hal_audio.py and returns 2.
    """
    raise NotImplementedError("M14: main")


if __name__ == "__main__":
    raise SystemExit(main())
