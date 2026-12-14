"""Voice trigger for the HAL gag: a phrase spotter and the event log.

Speech recognition is not feasible in numpy, so this is the one place a
non-numpy dependency is allowed: `vosk`, in the `voice` extra, imported inside
PhraseSpotter.__init__ at call time (like sounddevice in capture.py), and only
when no `recognizer` is passed. Tests pass a fake recognizer and never import vosk.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np

PHRASE = "claude disable lights"
REFRACTORY_S = 10.0
MODE_REFRACTORY_S = 2.0

# Spoken word -> App mode, for "claude <word> mode". Left out on purpose: hue and pong
# (not built; selecting them does nothing), hal (has PHRASE) and external.
VOICE_MODES: dict[str, str] = {
    "music": "music",
    "locate": "locate",
    "both": "both",
    "markers": "markers",
    "off": "off",
    "rainbow": "rainbow",
    "chase": "chase",
    "wave": "wave",
    "bloom": "bloom",
    "meter": "vu",
}


def _json_text(raw: str, key: str) -> str:
    """raw[key] from a recognizer's JSON answer; "" when it is not JSON or not a string."""
    try:
        value = json.loads(raw).get(key, "")
    except (ValueError, AttributeError):
        return ""
    return value if isinstance(value, str) else ""


def _heard(rec, pcm_int16: np.ndarray) -> str:
    """Feed one PCM chunk to a recognizer; the normalised (lower-case, single-spaced)
    text it heard: Result() at the end of an utterance, else the partial."""
    if rec.AcceptWaveform(np.ascontiguousarray(pcm_int16, dtype=np.int16).tobytes()):
        text = _json_text(rec.Result(), "text")
    else:
        text = _json_text(rec.PartialResult(), "partial")
    return " ".join(text.lower().split())


def _phrase_pattern(phrase: str) -> str:
    """Regex source matching `phrase` as whole words."""
    return r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"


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
        self._phrase = " ".join(phrase.lower().split())
        self._pattern = re.compile(_phrase_pattern(self._phrase))
        self._clock = clock
        self._refractory_s = refractory_s
        self._last_true: float | None = None
        if recognizer is None:
            # Imported here, never at module level: tests and imports run without vosk.
            # KaldiRecognizer(model, rate, grammar_json) restricts decoding to the listed
            # phrases (plus "[unk]"); it needs a model that supports a dynamic grammar.
            # A model that ignores it still returns free text, which feed() matches too.
            import vosk

            recognizer = vosk.KaldiRecognizer(
                vosk.Model(model_dir), rate, json.dumps([phrase, "[unk]"])
            )
        self._rec = recognizer

    _text = staticmethod(_json_text)

    def feed(self, pcm_int16: np.ndarray) -> bool:
        if len(pcm_int16) == 0:
            return False
        rec = self._rec
        if not self._pattern.search(_heard(rec, pcm_int16)):
            return False
        rec.Reset()
        now = self._clock()
        if self._last_true is not None and now - self._last_true < self._refractory_s:
            return False
        self._last_true = now
        return True


class CommandSpotter:
    """PhraseSpotter's job plus mode commands, from one grammar-restricted recognizer.

    Grammar: PHRASE, "claude <word> mode" for each word in VOICE_MODES, and "[unk]".
    With `recognizer` None, __init__ imports vosk (only then) and builds
    vosk.KaldiRecognizer(vosk.Model(model_dir), rate, json.dumps(grammar)).
    Text extraction is PhraseSpotter's (Result() at utterance end, else the partial;
    whole words, case-insensitive).

    feed(pcm_int16) -> str | None: "hal" when PHRASE is heard (at most once per
    refractory_s), or the mode name (VOICE_MODES value) for a mode phrase (at most
    once per MODE_REFRACTORY_S for the same command; a different command is not
    suppressed). The recognizer is Reset() on every detection, suppressed or not (a
    suppressed one does not restart its refractory period). None otherwise; never
    raises on silence or empty/garbled JSON.
    """

    def __init__(
        self,
        model_dir: str,
        rate: int = 16000,
        recognizer=None,
        clock: Callable[[], float] = time.monotonic,
        refractory_s: float = REFRACTORY_S,
    ):
        self._commands = {PHRASE: ("hal", refractory_s)}
        for word, mode in VOICE_MODES.items():
            self._commands[f"claude {word} mode"] = (mode, MODE_REFRACTORY_S)
        self._pattern = re.compile("|".join(_phrase_pattern(p) for p in self._commands))
        self._clock = clock
        self._last: dict[str, float] = {}  # command -> time it last fired
        if recognizer is None:
            # Imported here, never at module level: tests and imports run without vosk.
            import vosk

            grammar = json.dumps([*self._commands, "[unk]"])
            recognizer = vosk.KaldiRecognizer(vosk.Model(model_dir), rate, grammar)
        self._rec = recognizer

    def feed(self, pcm_int16: np.ndarray) -> str | None:
        if len(pcm_int16) == 0:
            return None
        rec = self._rec
        found = self._pattern.search(_heard(rec, pcm_int16))
        if not found:
            return None
        rec.Reset()
        command, refractory_s = self._commands[found.group(0)]
        now = self._clock()
        last = self._last.get(command)
        if last is not None and now - last < refractory_s:
            return None
        self._last[command] = now
        return command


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
        self._clock = clock
        self._sleep = sleep
        self._poll_s = poll_s
        self._lock = threading.Lock()
        self._events: deque[tuple[str, int]] = deque(maxlen=100)
        self._last = 0

    @property
    def last_id(self) -> int:
        """Id of the newest event, 0 when there is none."""
        with self._lock:
            return self._last

    def publish(self, name: str) -> int:
        """Append an event called `name` (for example "hal"); returns its id."""
        with self._lock:
            self._last += 1
            self._events.append((name, self._last))
            return self._last

    def _first_after(self, after_id: int) -> tuple[str, int] | None:
        with self._lock:
            for name, eid in self._events:
                if eid > after_id:
                    return name, eid
        return None

    def wait(self, after_id: int, timeout_s: float) -> tuple[str, int] | None:
        """The first event with id > after_id as (name, id), waiting up to timeout_s
        for one to be published; None on timeout. timeout_s <= 0 never waits.
        Events are kept for the process's lifetime or the newest 100, whichever
        is shorter (an older id is answered with the oldest kept event).
        """
        deadline = self._clock() + timeout_s
        while True:
            found = self._first_after(after_id)
            if found is not None:
                return found
            if timeout_s <= 0 or self._clock() >= deadline:
                return None
            self._sleep(self._poll_s)
