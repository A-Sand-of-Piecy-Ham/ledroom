"""M13: the HAL sequence: red_eye, hal_eye, hal_frame, App.trigger_hal, POST /api/hal."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from ledroom import effects
from ledroom.api import make_server
from ledroom.app import App, FileSource, State, render

N = 100
EPS = 0.01
DARK, ON, OFF = effects.HAL_DARK_S, effects.HAL_FLASH_ON_S, effects.HAL_FLASH_OFF_S
EYE0, TOTAL = effects.HAL_EYE_START_S, effects.HAL_TOTAL_S


def _lit(rgb):
    return rgb.astype(int).sum(axis=1)


# --- red_eye / hal_eye ----------------------------------------------------------------


def test_red_eye_has_a_hot_core_and_a_red_glow():
    rgb = effects.red_eye(N, 50.0)
    assert rgb.shape == (N, 3) and rgb.dtype == np.uint8
    assert rgb[50, 0] == 255 and rgb[50, 0] > rgb[50, 1] > rgb[50, 2] > 0  # orange-white core
    assert rgb[40, 0] > 0 and rgb[40, 1] == 0 and rgb[40, 2] == 0  # glow: pure red
    assert _lit(rgb)[50] > _lit(rgb)[45] > _lit(rgb)[40] > _lit(rgb)[20]
    assert np.abs(rgb[50 - np.arange(50)].astype(int) - rgb[50 + np.arange(50)]).max() <= 1


def test_red_eye_blink_scales_everything():
    assert not effects.red_eye(N, 50.0, blink=0.0).any()
    half = effects.red_eye(N, 50.0, blink=0.5)
    assert half[50, 0] == pytest.approx(128, abs=1)


def test_red_eye_off_the_strip_does_not_raise():
    rgb = effects.red_eye(N, -20.0)
    assert rgb.shape == (N, 3) and _lit(rgb)[0] > _lit(rgb)[30]


def test_hal_eye_sweeps_the_strip_and_blinks():
    c = (N - 1) / 2
    assert abs(int(np.argmax(_lit(effects.hal_eye(N, 0.0)))) - c) <= 1  # starts mid-strip
    assert int(np.argmax(_lit(effects.hal_eye(N, 2.0)))) >= N - 3  # a quarter period: far end
    assert int(np.argmax(_lit(effects.hal_eye(N, 6.0)))) <= 2  # three quarters: near end
    for u in np.arange(0.0, 30.0, 0.25):
        assert effects.hal_eye(N, float(u)).shape == (N, 3)
    assert effects.hal_eye(N, 2.8).any() and effects.hal_eye(N, 0.0).any()
    assert not effects.hal_eye(N, 2.9).any() and not effects.hal_eye(N, 5.9).any()  # blinks


# --- hal_frame ------------------------------------------------------------------------


def test_hal_frame_dark_then_three_red_flashes():
    for t in (-1.0, 0.0, DARK - EPS):
        f = effects.hal_frame(N, t)
        assert f is not None and f.shape == (N, 3) and not f.any()
    for k in range(effects.HAL_FLASH_COUNT):
        start = DARK + k * (ON + OFF)
        for t in (start + EPS, start + ON - EPS):
            assert np.array_equal(effects.hal_frame(N, t), effects.solid(N, (255, 0, 0)))
        for t in (start + ON + EPS, start + ON + OFF - EPS):
            assert not effects.hal_frame(N, t).any()


def test_hal_frame_then_the_eye_then_none():
    for t in (EYE0, EYE0 + 5.5, TOTAL - EPS):
        want = effects.hal_eye(N, t - EYE0)
        assert np.array_equal(effects.hal_frame(N, t), want)
    f = effects.hal_frame(N, EYE0 + 5.0)
    peak = f[int(np.argmax(_lit(f)))]
    assert peak[0] > peak[1] and (f.sum(axis=1) == 0).any()  # red, and not a full-strip flash
    assert not effects.hal_frame(N, EYE0 + 2.9).any()  # a blink
    assert effects.hal_frame(N, TOTAL) is None and effects.hal_frame(N, 500.0) is None


# --- render ---------------------------------------------------------------------------


def _xy(n):
    return np.stack([np.linspace(0, 5, n), np.zeros(n)], axis=1)


def test_render_hal_without_a_trigger_is_the_eye_at_t():
    n = 60
    out = render("hal", 3.0, [0.2] * 7, 0.0, None, _xy(n))
    assert np.array_equal(out, effects.hal_eye(n, 3.0))


def test_render_hal_with_hal_t_is_the_timeline():
    n = 60
    out = render("hal", 99.0, [0.2] * 7, 0.0, None, _xy(n), hal_t=DARK + 0.1)
    assert np.array_equal(out, effects.solid(n, (255, 0, 0)))
    over = render("hal", 99.0, [0.2] * 7, 0.0, None, _xy(n), hal_t=TOTAL + 1)
    assert over.shape == (n, 3) and not over.any()


# --- App.trigger_hal ------------------------------------------------------------------


class _Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class _Sender:
    def __init__(self):
        self.frames = []

    def send(self, rgb):
        self.frames.append(rgb.copy())


class _Events:
    def __init__(self):
        self.names = []

    def publish(self, name):
        self.names.append(name)
        return len(self.names)


def _app(cfg, clock, **kw):
    srcs = {
        a.name: FileSource(np.zeros((16000, len(a.mic_x)), np.float32), cfg.audio.rate, clock)
        for a in cfg.arrays
    }
    sender = _Sender()
    return App(cfg, srcs, sender, clock=clock, **kw), sender


def _step(app, clock, t):
    clock.t = t
    return app.step(t)


def test_trigger_runs_the_sequence_and_restores_the_mode(cfg):
    clock, events = _Clock(100.0), _Events()
    app, sender = _app(cfg, clock, events=events)
    app.set_mode("rainbow")
    app.trigger_hal()
    assert events.names == ["hal"]
    assert _step(app, clock, 100.0).mode == "hal" and not sender.frames[-1].any()  # dark
    _step(app, clock, 100.0 + DARK + 0.1)
    f = sender.frames[-1]
    assert f[:, 0].min() > 0 and not f[:, 1:].any()  # a red flash (after brightness and cap)
    assert _step(app, clock, 100.0 + EYE0 + 5.0).mode == "hal"
    assert _step(app, clock, 100.0 + TOTAL - 0.1).mode == "hal"
    after = _step(app, clock, 100.0 + TOTAL + 0.1)
    assert after.mode == "rainbow" and app.state.mode == "rainbow"
    _step(app, clock, 100.0 + TOTAL + 0.2)
    assert sender.frames[-1].any()  # the rainbow is back


def test_a_second_trigger_restarts_but_restores_the_first_mode(cfg):
    clock = _Clock(10.0)
    app, _ = _app(cfg, clock)
    app.set_mode("chase")
    app.trigger_hal()
    clock.t = 15.0
    app.trigger_hal()  # while active
    assert _step(app, clock, 15.0 + TOTAL - 1.0).mode == "hal"  # timeline restarted at 15
    assert _step(app, clock, 15.0 + TOTAL + 0.1).mode == "chase"


def test_set_mode_hal_by_hand_shows_the_eye_forever(cfg):
    clock = _Clock(0.0)
    app, sender = _app(cfg, clock)
    app.set_mode("hal")
    for t in (1.0, 50.0, 500.0):
        assert _step(app, clock, t).mode == "hal"
    assert sender.frames[-1].any()


# --- POST /api/hal --------------------------------------------------------------------


def _post(url):
    req = urllib.request.Request(url, data=b"{}", method="POST")
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _serve(cfg, **kw):
    srv = make_server("127.0.0.1", 0, cfg, State, lambda m: None, **kw)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, f"http://127.0.0.1:{srv.server_address[1]}"


def test_post_hal_triggers_and_answers_202(cfg):
    calls = []
    srv, th, base = _serve(cfg, trigger_hal=lambda: calls.append(1))
    plain, th2, base2 = _serve(cfg)
    try:
        assert _post(base + "/api/hal") == (202, {"hal": True})
        assert calls == [1]
        code, _ = _post(base2 + "/api/hal")  # no trigger wired: not found
        assert code == 404
    finally:
        for s, t in ((srv, th), (plain, th2)):
            s.shutdown()
            s.server_close()
            t.join(timeout=3)
