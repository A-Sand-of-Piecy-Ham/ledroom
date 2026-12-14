"""Voice mode commands: CommandSpotter, VOICE_MODES and the App's handling of what
the spotter returns. Fake recognizers and clocks only: no vosk."""

import json
import sys
import types

import numpy as np
import pytest

from ledroom.app import MODES, App, FileSource
from ledroom.voice import PHRASE, VOICE_MODES, CommandSpotter

PCM = np.zeros(1600, dtype=np.int16)


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeRecognizer:
    """Plays a script of (utterance_ended, text) answers, one per AcceptWaveform."""

    def __init__(self, script):
        self.script = list(script)
        self.resets = 0
        self._now = (False, "")

    def AcceptWaveform(self, data):  # noqa: N802 - Vosk's spelling
        self._now = self.script.pop(0)
        return self._now[0]

    def Result(self):  # noqa: N802
        return json.dumps({"text": self._now[1]})

    def PartialResult(self):  # noqa: N802
        return json.dumps({"partial": self._now[1]})

    def Reset(self):  # noqa: N802
        self.resets += 1


class RawRecognizer(FakeRecognizer):
    def __init__(self, raw):
        super().__init__([(True, "")])
        self.raw = raw

    def Result(self):  # noqa: N802
        return self.raw


def spotter(script, clock=None):
    rec = FakeRecognizer(script)
    return CommandSpotter("unused", recognizer=rec, clock=clock or Clock()), rec


@pytest.mark.parametrize("word,mode", sorted(VOICE_MODES.items()))
def test_each_spoken_word_gives_its_mode(word, mode):
    spot, _ = spotter([(True, f"claude {word} mode")])
    assert spot.feed(PCM) == mode
    assert mode in MODES


def test_meter_is_vu_and_the_table_is_complete():
    assert VOICE_MODES["meter"] == "vu"
    assert set(VOICE_MODES) == {
        "music", "locate", "both", "markers", "off", "rainbow", "chase", "wave", "bloom", "meter",
    }  # fmt: skip
    for left_out in ("hue", "pong", "hal", "external", "vu"):
        assert left_out not in VOICE_MODES


@pytest.mark.parametrize("word", ["hue", "pong", "hal", "external"])
def test_unbuilt_and_reserved_modes_are_not_matched(word):
    spot, rec = spotter([(True, f"claude {word} mode")])
    assert spot.feed(PCM) is None
    assert rec.resets == 0


def test_disable_phrase_gives_hal_case_insensitive_and_whole_words():
    spot, _ = spotter([(True, "Claude  DISABLE lights"), (True, "claude disable lightsx")])
    assert spot.feed(PCM) == "hal"
    assert spot.feed(PCM) is None


def test_partial_result_matches():
    spot, _ = spotter([(False, "claude rainbow mode")])
    assert spot.feed(PCM) == "rainbow"


def test_same_command_suppressed_within_two_seconds_but_not_a_different_one():
    clock = Clock()
    spot, rec = spotter(
        [(True, "claude wave mode")] * 2
        + [(True, "claude chase mode"), (True, "claude wave mode")],
        clock,
    )
    assert spot.feed(PCM) == "wave"
    clock.t = 1.9
    assert spot.feed(PCM) is None
    assert rec.resets == 2  # reset even when suppressed
    assert spot.feed(PCM) == "chase"  # a different command is not suppressed
    clock.t = 2.1  # the suppressed wave did not restart its period: 2.1 s since the last fired
    assert spot.feed(PCM) == "wave"


def test_hal_refractory_is_ten_seconds():
    clock = Clock()
    spot, _ = spotter([(True, PHRASE)] * 3, clock)
    assert spot.feed(PCM) == "hal"
    clock.t = 9.0
    assert spot.feed(PCM) is None
    clock.t = 10.0
    assert spot.feed(PCM) == "hal"


def test_reset_called_on_detection_only():
    spot, rec = spotter([(True, "hello there"), (True, "claude both mode")])
    spot.feed(PCM)
    assert rec.resets == 0
    spot.feed(PCM)
    assert rec.resets == 1


@pytest.mark.parametrize("raw", ["", "not json", "[]", "null", '{"text": 5}', "{}"])
def test_garbled_json_returns_none(raw):
    spot = CommandSpotter("unused", recognizer=RawRecognizer(raw))
    assert spot.feed(PCM) is None


def test_empty_pcm_returns_none_without_touching_the_recognizer():
    spot, rec = spotter([])
    assert spot.feed(PCM[:0]) is None
    assert rec.resets == 0


def test_grammar_given_to_vosk_holds_every_phrase(monkeypatch):
    seen = {}
    fake = types.ModuleType("vosk")
    fake.Model = lambda d: ("model", d)
    fake.KaldiRecognizer = lambda model, rate, grammar: (
        seen.update(model=model, rate=rate, grammar=json.loads(grammar)) or FakeRecognizer([])
    )
    monkeypatch.setitem(sys.modules, "vosk", fake)
    CommandSpotter("some/dir", rate=8000)
    assert seen["model"] == ("model", "some/dir") and seen["rate"] == 8000
    want = {PHRASE, "[unk]"} | {f"claude {w} mode" for w in VOICE_MODES}
    assert set(seen["grammar"]) == want
    assert "claude hue mode" not in seen["grammar"]
    assert "claude pong mode" not in seen["grammar"]


# --- App ------------------------------------------------------------------------------


class Sender:
    def send(self, rgb):
        pass


class ScriptedSpotter:
    def __init__(self, answer):
        self.answer = answer

    def feed(self, pcm):
        return self.answer


def _run(cfg, answer):
    clock = Clock()
    ramp = (np.arange(48000) / 20000.0).astype(np.float32)
    srcs = {
        a.name: FileSource(np.tile(ramp[:, None], (1, len(a.mic_x))), cfg.audio.rate, clock)
        for a in cfg.arrays
    }
    app = App(cfg, srcs, Sender(), clock=clock, voice=ScriptedSpotter(answer))
    app.set_mode("music")
    for t in (0.0, 0.1):
        clock.t = t
        app.step(t)
    return app, clock


def test_app_sets_the_mode_a_spotter_names(cfg):
    app, clock = _run(cfg, "rainbow")
    clock.t = 0.2
    assert app.step(0.2).mode == "rainbow"


@pytest.mark.parametrize("answer", [True, "hal"])
def test_app_still_triggers_hal(cfg, answer):
    app, clock = _run(cfg, answer)
    clock.t = 0.2
    assert app.step(0.2).mode == "hal"


@pytest.mark.parametrize("answer", [None, False, "nonsense"])
def test_app_ignores_other_answers(cfg, answer):
    app, clock = _run(cfg, answer)
    clock.t = 0.2
    assert app.step(0.2).mode == "music"
