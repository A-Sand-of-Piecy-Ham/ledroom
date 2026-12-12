"""Voice trigger for the HAL gag: a phrase spotter and the event log. Stubs for M14.

Speech recognition is not feasible in numpy, so this is the one place a
non-numpy dependency is allowed: `vosk`, in the `voice` extra, imported inside
PhraseSpotter.__init__ at call time (like sounddevice in capture.py), and only
when no `recognizer` is passed. Tests pass a fake recognizer and never import vosk.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

PHRASE = "claude disable lights"
REFRACTORY_S = 10.0


class PhraseSpotter:
    """Listens to a PCM stream for one phrase.

    model_dir: a Vosk model folder (vosk-model-small-en-us-0.15; fetched by the
        deploy script, not committed). With `recognizer` None, __init__ imports
        vosk and builds vosk.KaldiRecognizer(vosk.Model(model_dir), rate,
        json.dumps([phrase, "[unk]"])). OSError/LookupError from vosk pass up.
    recognizer: anything with AcceptWaveform(bytes) -> bool (True at the end of
        an utterance), Result() and PartialResult() -> JSON strings
        ({"text": ...} and {"partial": ...}), and Reset(). Tests pass a fake.
    clock: seconds, default time.monotonic; tests pass a fake.

    feed(pcm_int16) -> bool: pcm_int16 is a mono int16 numpy array at `rate`.
    Pass pcm.tobytes() to AcceptWaveform; then read the text from Result() when
    it returned True, else from PartialResult()["partial"]. A detection is
    `phrase` appearing as whole words in that text (case-insensitive). It
    returns True when a detection happens and at least refractory_s has passed
    since the last time it returned True (the first is always allowed), and
    calls recognizer.Reset() on every detection, even a suppressed one (a
    suppressed one does not restart the refractory period). Otherwise False.
    Never raises on silence or empty text.
    """

    def __init__(
        self,
        model_dir: str,
        phrase: str = PHRASE,
        rate: int = 16000,
        recognizer=None,
        clock: Callable[[], float] = time.monotonic,
        refractory_s: float = REFRACTORY_S,
    ):
        raise NotImplementedError("M14: PhraseSpotter.__init__")

    def feed(self, pcm_int16: np.ndarray) -> bool:
        raise NotImplementedError("M14: PhraseSpotter.feed")


class EventLog:
    """Numbered events for the PC to long-poll. Thread-safe (the API threads read,
    the app thread writes). Ids start at 1 and rise by 1.

    clock / sleep: injected so tests run instantly. wait() polls every poll_s
    with sleep(poll_s), so a fake sleep that advances a fake clock works.
    """

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_s: float = 0.05,
    ):
        raise NotImplementedError("M14: EventLog.__init__")

    @property
    def last_id(self) -> int:
        """Id of the newest event, 0 when there is none."""
        raise NotImplementedError("M14: EventLog.last_id")

    def publish(self, name: str) -> int:
        """Append an event called `name` (for example "hal"); returns its id."""
        raise NotImplementedError("M14: EventLog.publish")

    def wait(self, after_id: int, timeout_s: float) -> tuple[str, int] | None:
        """The first event with id > after_id as (name, id), waiting up to timeout_s
        for one to be published; None on timeout. timeout_s <= 0 never waits.
        Events are kept for the process's lifetime or the newest 100, whichever
        is shorter (an older id is answered with the oldest kept event).
        """
        raise NotImplementedError("M14: EventLog.wait")
