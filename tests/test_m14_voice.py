"""M14: the voice trigger: PhraseSpotter, EventLog, GET /api/events, the App's feed,
and the PC side (pc/hal_voice.py, pc/render_hal_audio.py). Fake recognizers and
fake clocks only: no vosk, no Windows, no network beyond 127.0.0.1."""

import importlib.util
import json
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from ledroom import effects
from ledroom.api import make_server
from ledroom.app import App, FileSource, State
from ledroom.voice import EventLog, PhraseSpotter

ROOT = Path(__file__).resolve().parent.parent


def _load_pc(name):
    spec = importlib.util.spec_from_file_location(f"pc_{name}", ROOT / "pc" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


# --- PhraseSpotter --------------------------------------------------------------------


class FakeRecognizer:
    """Plays a script of (utterance_ended, text) answers, one per AcceptWaveform."""

    def __init__(self, script):
        self.script = list(script)
        self.fed, self.resets = [], 0
        self._now = (False, "")

    def AcceptWaveform(self, data):  # noqa: N802 - Vosk's spelling
        self.fed.append(data)
        self._now = self.script.pop(0)
        return self._now[0]

    def Result(self):  # noqa: N802
        return json.dumps({"text": self._now[1]})

    def PartialResult(self):  # noqa: N802
        return json.dumps({"partial": self._now[1]})

    def Reset(self):  # noqa: N802
        self.resets += 1


CHUNK = np.zeros(1600, np.int16)


def _spotter(script, clock=None, **kw):
    rec = FakeRecognizer(script)
    return PhraseSpotter("no-model", recognizer=rec, clock=clock or Clock(), **kw), rec


def test_spotter_fires_on_the_final_result_and_gets_raw_bytes(monkeypatch):
    monkeypatch.setitem(sys.modules, "vosk", None)  # any import of vosk would raise
    sp, rec = _spotter(
        [(False, ""), (False, "claude"), (False, "claude disable"), (True, "claude disable lights")]
    )
    assert [sp.feed(CHUNK) for _ in range(4)] == [False, False, False, True]
    assert rec.resets == 1
    assert rec.fed[0] == CHUNK.tobytes() and len(rec.fed[0]) == 3200


def test_spotter_fires_on_a_partial_result_too():
    sp, _ = _spotter([(False, "claude disable lights")])
    assert sp.feed(CHUNK) is True


@pytest.mark.parametrize(
    "text, hit",
    [
        ("Claude DISABLE lights please", True),
        ("so claude disable lights", True),
        ("claudes disable lights", False),
        ("claude disable light", False),
        ("disable lights", False),
        ("[unk]", False),
        ("", False),
    ],
)
def test_spotter_matches_whole_words_case_insensitively(text, hit):
    sp, _ = _spotter([(True, text)])
    assert sp.feed(CHUNK) is hit


def test_spotter_refractory_counts_from_the_last_true():
    clock = Clock()
    sp, rec = _spotter([(True, "claude disable lights")] * 4, clock)
    clock.t = 0.0
    assert sp.feed(CHUNK) is True
    clock.t = 5.0
    assert sp.feed(CHUNK) is False  # suppressed, still reset
    clock.t = 9.9
    assert sp.feed(CHUNK) is False
    clock.t = 10.0
    assert sp.feed(CHUNK) is True
    assert rec.resets == 4


# --- EventLog -------------------------------------------------------------------------


def test_event_ids_and_immediate_waits():
    log = EventLog()
    assert log.last_id == 0 and log.wait(0, 0) is None
    assert log.publish("hal") == 1 and log.publish("hal") == 2
    assert log.last_id == 2
    assert log.wait(0, 0) == ("hal", 1) and log.wait(1, 0) == ("hal", 2)
    assert log.wait(2, 0) is None and log.wait(2, -1) is None


def test_wait_returns_an_event_published_while_waiting():
    clock = Clock()
    log = None

    def sleep(s):
        clock.t += s
        if clock.t >= 0.2 and log.last_id == 0:
            log.publish("hal")

    log = EventLog(clock=clock, sleep=sleep)
    assert log.wait(0, 5.0) == ("hal", 1)
    assert 0.2 <= clock.t < 0.5


def test_wait_times_out_with_none():
    clock = Clock()
    log = EventLog(clock=clock, sleep=lambda s: setattr(clock, "t", clock.t + s))
    assert log.wait(0, 1.0) is None
    assert 1.0 <= clock.t < 1.2


def test_only_the_newest_hundred_events_are_kept():
    log = EventLog()
    for _ in range(150):
        log.publish("hal")
    assert log.wait(0, 0) == ("hal", 51)  # the oldest kept
    assert log.wait(140, 0) == ("hal", 141)


# --- GET /api/events ------------------------------------------------------------------


class FakeEvents:
    last_id = 7

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def wait(self, after, timeout):
        self.calls.append((after, timeout))
        return self.answer


def _get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _serve(cfg, **kw):
    srv = make_server("127.0.0.1", 0, cfg, State, lambda m: None, **kw)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, f"http://127.0.0.1:{srv.server_address[1]}"


def test_events_endpoint_long_polls(cfg):
    hit, miss = FakeEvents(("hal", 8)), FakeEvents(None)
    plain = _serve(cfg)
    servers = [_serve(cfg, events=hit, event_timeout_s=0.5), _serve(cfg, events=miss), plain]
    try:
        code, body = _get(servers[0][2] + "/api/events?after=3")
        assert code == 200 and json.loads(body) == {"event": "hal", "id": 8}
        assert hit.calls == [(3, 0.5)]
        _get(servers[0][2] + "/api/events")  # no after: only newer than last_id
        assert hit.calls[-1] == (7, 0.5)
        code, body = _get(servers[1][2] + "/api/events?after=1")
        assert code == 204 and body == b"" and miss.calls == [(1, 30.0)]
        assert _get(plain[2] + "/api/events")[0] == 404  # not wired: not found
    finally:
        for srv, th, _ in servers:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3)


# --- App feeds the spotter ------------------------------------------------------------


class FakeSpotter:
    def __init__(self, fire_on_call):
        self.chunks, self.fire_on_call = [], fire_on_call

    def feed(self, pcm):
        self.chunks.append(pcm)
        return len(self.chunks) == self.fire_on_call


class Events:
    def __init__(self):
        self.names = []

    def publish(self, name):
        self.names.append(name)


class Sender:
    def send(self, rgb):
        pass


def test_app_streams_new_audio_to_the_spotter_and_triggers(cfg):
    clock = Clock()
    ramp = (np.arange(48000) / 20000.0).astype(np.float32)  # sample i = i / 20000
    srcs = {
        a.name: FileSource(np.tile(ramp[:, None], (1, len(a.mic_x))), cfg.audio.rate, clock)
        for a in cfg.arrays
    }
    spot, events = FakeSpotter(fire_on_call=3), Events()
    app = App(cfg, srcs, Sender(), clock=clock, events=events, voice=spot)
    app.set_mode("music")
    for t in (0.0, 0.1, 0.2, 0.3):
        clock.t = t
        app.step(t)
    assert len(spot.chunks) == 3  # the first call had nothing new
    assert all(c.dtype == np.int16 and len(c) == 1600 for c in spot.chunks)
    fed = np.concatenate(spot.chunks).astype(int)
    want = np.arange(4800) / 20000.0 * 32767
    assert np.abs(fed - want).max() <= 1  # each sample once, in order
    assert events.names == ["hal"]
    clock.t = 0.4
    assert app.step(0.4).mode == "hal"


# --- pc/hal_voice.py ------------------------------------------------------------------


class Resp:
    def __init__(self, status, body=b""):
        self.status, self._body = status, body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_fetch_event_parses_200_and_204():
    hv = _load_pc("hal_voice")
    seen = []

    def opener(url, timeout):
        seen.append((url, timeout))
        return Resp(200, b'{"event": "hal", "id": 4}') if "after=3" in url else Resp(204)

    assert hv.fetch_event("http://pi:8437/", 3, 12.0, opener) == ("hal", 4)
    assert seen == [("http://pi:8437/api/events?after=3", 12.0)]
    assert hv.fetch_event("http://pi:8437", 9, 12.0, opener) is None
    hv.fetch_event("http://pi:8437", None, 12.0, opener)
    assert seen[-1][0] == "http://pi:8437/api/events"


def test_listen_plays_on_hal_and_survives_errors():
    hv = _load_pc("hal_voice")
    script = [None, ("hal", 1), ("other", 2), OSError("tailscale down"), ("hal", 3)]
    afters, plays, sleeps = [], [], []

    def poll(after):
        afters.append(after)
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    n = hv.listen(poll, lambda: plays.append(1), stop=lambda: not script, sleep=sleeps.append)
    assert n == 2 and len(plays) == 2
    assert afters == [None, None, 1, 2, 2]
    assert sleeps == [hv.RETRY_S]


# --- pc/render_hal_audio.py -----------------------------------------------------------


@pytest.fixture(scope="module")
def ra():
    return _load_pc("render_hal_audio")


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def test_drone_is_a_steady_quiet_hum(ra):
    d = np.asarray(ra.drone(2.0, ra.RATE))
    assert len(d) == round(2.0 * ra.RATE)
    assert 0.297 <= np.abs(d).max() <= 0.303
    assert _rms(d[: ra.RATE // 2]) == pytest.approx(_rms(d[-ra.RATE // 2 :]), rel=0.1)


def test_stinger_decays_and_is_repeatable(ra):
    s = np.asarray(ra.stinger(ra.RATE, 0.6))
    assert len(s) == round(0.6 * ra.RATE)
    assert 0.5 <= np.abs(s).max() <= 0.9
    tenth = len(s) // 10
    assert _rms(s[:tenth]) > 3 * _rms(s[-tenth:])
    assert list(s) == ra.stinger(ra.RATE, 0.6)


def test_pitch_down_lengthens_without_getting_louder(ra):
    x = list(np.sin(np.linspace(0, 200, 4000)) * 0.7)
    y = ra.pitch_down(x, 0.8)
    assert len(y) == round(4000 / 0.8) and max(abs(v) for v in y) <= 0.7 + 1e-9
    assert len(ra.pitch_down(x, 1.0)) == 4000


def test_reverb_adds_a_tail_after_the_dry_signal(ra):
    x = [0.8] + [0.0] * 999
    y = np.asarray(ra.reverb(x, ra.RATE, 0.3, 0.4))
    assert len(y) == 1000 + round(0.4 * ra.RATE) and y[0] == pytest.approx(0.8)
    assert np.abs(y[1000:]).max() > 1e-3  # the 71 ms echo (index 1565) lands in the tail
    assert y[round(0.037 * ra.RATE)] == pytest.approx(0.8 * 0.3, abs=1e-6)


def test_mix_places_clips_and_limits_the_peak(ra):
    out = ra.mix([(0.5, [0.2] * 10), (1.0, [0.3] * 10_000)], 1.5, 1000)
    assert len(out) == 1500
    assert out[499] == 0 and out[500] == pytest.approx(0.2) and out[1000] == pytest.approx(0.3)
    loud = ra.mix([(0.0, [0.9] * 100), (0.0, [0.7] * 100)], 0.2, 1000)
    assert max(loud) == pytest.approx(0.95) and loud[0] / loud[150 - 100] == pytest.approx(1.0)


def test_track_has_the_voice_a_drone_and_three_stingers(ra):
    rate = ra.RATE
    voice = [0.0] * rate
    track = np.asarray(ra.build_track(voice, rate))
    assert len(track) == round(ra.TOTAL_S * rate) and np.abs(track).max() <= 0.95
    assert ra.FLASH_START_S == effects.HAL_DARK_S and ra.TOTAL_S == effects.HAL_TOTAL_S
    pre = _rms(track[round(0.5 * rate) : round(1.0 * rate)])
    assert pre > 0  # the drone is there before anything flashes
    for k in range(3):
        a = round((ra.FLASH_START_S + k) * rate)
        assert _rms(track[a : a + rate // 2]) > 1.5 * pre
    quiet = round((ra.FLASH_START_S + 3.5) * rate)
    assert _rms(track[quiet : quiet + rate // 2]) == pytest.approx(pre, rel=0.2)
    louder = np.asarray(ra.build_track([0.5] * rate, rate))
    assert np.abs(louder[:rate]).max() > np.abs(track[:rate]).max()  # the voice is in


def test_wav_round_trip(ra, tmp_path):
    x = [0.0, 0.5, -0.5, 1.0, -1.0, 2.0]  # 2.0 is clipped to 1.0
    p = str(tmp_path / "t.wav")
    ra.write_wav(p, x, 8000)
    y, rate = ra.read_wav(p)
    assert rate == 8000 and len(y) == 6
    assert y == pytest.approx([0.0, 0.5, -0.5, 1.0, -1.0, 1.0], abs=1e-4)


# --- run wiring ------------------------------------------------------------------------
def test_build_voice_absent_model_dir_runs_without_voice(tmp_path):
    from ledroom.app import _build_voice

    cfg = tmp_path / "room.toml"
    cfg.write_text(f'[voice]\nmodel_dir = "{tmp_path / "nope"}"\narray = "kinect"\n')
    msgs: list[str] = []
    assert _build_voice(str(cfg), 16000, log=msgs.append) is None
    assert msgs and "voice off" in msgs[0]


def test_build_voice_vosk_missing_is_a_warning(tmp_path, monkeypatch):
    from ledroom.app import _build_voice, _voice_settings

    (tmp_path / "model").mkdir()
    cfg = tmp_path / "room.toml"
    cfg.write_text(f'[voice]\nmodel_dir = "{tmp_path / "model"}"\narray = "kinect"\n')
    monkeypatch.setitem(sys.modules, "vosk", None)
    msgs: list[str] = []
    assert _build_voice(str(cfg), 16000, log=msgs.append) is None
    assert "voice off" in msgs[0]
    assert _voice_settings(str(cfg))[1] == "kinect"
