"""M6: rendering, the replay source and the app loop, on synthetic arrays.

run_service and run_doa_monitor start live capture and a server and are checked by
hand on the Pi at Checkpoint B (`ledroom run --replay DIR` is the hardware-free try).
"""

import dataclasses
import threading
import time

import numpy as np
import pytest

from ledroom import effects, leds, sim
from ledroom.app import MODES, App, FileSource, State, render
from ledroom.config import Config

RATE = 16000
SRC = (3.0, 3.0)  # the talker's room position


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class Sender:
    def __init__(self):
        self.frames = []

    def send(self, rgb):
        self.frames.append(rgb.copy())


def talker_arrays(cfg: Config, clock, silence_s=1.0, talk_s=3.0, amp=0.3):
    """A FileSource per array: quiet independent noise, then one talker at SRC."""
    rng = np.random.default_rng(0)
    n_sil, n_talk = int(silence_s * RATE), int(talk_s * RATE)
    speech = amp * sim.band_noise(n_talk, RATE, 300, 3400, seed=4)
    out = {}
    for a in cfg.arrays:
        th = sim.bearing_from(a.position, a.facing_deg, SRC)
        talk = sim.simulate_array(speech, a.mic_x, th, RATE)
        quiet = 1e-4 * rng.standard_normal((n_sil, len(a.mic_x)))
        out[a.name] = FileSource(np.vstack([quiet, talk]).astype(np.float32), RATE, clock)
    return out


def with_leds(cfg: Config, **kw) -> Config:
    return dataclasses.replace(cfg, leds=dataclasses.replace(cfg.leds, **kw))


# --- render ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def led_xy(cfg):
    return leds.led_positions(cfg.leds.path, cfg.leds.count)


LEVELS = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.9, 0.5])


@pytest.mark.parametrize("mode", MODES)
def test_render_shape_and_dtype_for_every_mode(mode, led_xy):
    for pos in (None, (2.0, 0.0)):
        out = render(mode, 1.0, LEVELS, 0.3, pos, led_xy)
        assert out.shape == (len(led_xy), 3) and out.dtype == np.uint8


def test_render_off_is_black_and_markers_is_the_pattern(led_xy):
    assert not render("off", 0.0, LEVELS, 1.0, (2.0, 0.0), led_xy).any()
    assert np.array_equal(
        render("markers", 0.0, LEVELS, 0.0, None, led_xy), effects.markers(len(led_xy))
    )


def test_render_music_is_spectrum_plus_flash(led_xy):
    n = len(led_xy)
    assert np.array_equal(
        render("music", 0.0, LEVELS, 0.0, None, led_xy), effects.spectrum_smooth(LEVELS, n)
    )
    want = effects.flash(effects.spectrum_smooth(LEVELS, n), 0.5)
    assert np.array_equal(render("music", 0.0, LEVELS, 0.5, None, led_xy), want)


def test_render_locate_lights_the_nearest_leds(led_xy):
    pos = tuple(led_xy[120] + [0.0, 0.05])
    out = render("locate", 0.0, LEVELS, 0.0, pos, led_xy)
    assert abs(int(np.argmax(out.astype(int).sum(axis=1))) - 120) <= 1
    far = out[np.linalg.norm(led_xy - pos, axis=1) > 3.0]
    assert far.astype(int).sum(axis=1).max() < out[120].astype(int).sum() / 2


def test_render_locate_without_a_position_breathes(led_xy):
    lo = render("locate", 0.0, LEVELS, 0.0, None, led_xy)
    hi = render("locate", 2.0, LEVELS, 0.0, None, led_xy)  # half the 4 s default period
    assert (lo == lo[0]).all() and (hi == hi[0]).all()  # one colour along the whole strip
    assert hi.astype(int).sum() > lo.astype(int).sum() > 0


def test_render_both_dims_the_spectrum_and_adds_the_spotlight(led_xy):
    full = np.ones(7)
    dim = render("both", 0.0, full, 0.0, None, led_xy)
    assert dim.max() <= 80 and dim.max() >= 70  # 30% of 255
    pos = tuple(led_xy[200])
    lit = render("both", 0.0, full, 0.0, pos, led_xy)
    assert abs(int(np.argmax(lit.astype(int).sum(axis=1))) - 200) <= 1
    assert lit.dtype == np.uint8 and lit.astype(int).sum() > dim.astype(int).sum()


# --- FileSource -----------------------------------------------------------------------


def test_file_source_follows_the_clock_and_loops():
    samples = np.arange(1000, dtype=np.float32)[:, None] * np.ones((1, 2), np.float32)
    clock = FakeClock(5.0)
    fs = FileSource(samples, 100, clock)  # 10 s of audio at 100 Hz
    clock.t = 7.0  # 2 s after the start: position 200
    out = fs.latest(50)
    assert out.shape == (50, 2) and np.array_equal(out[:, 0], np.arange(150, 200))
    clock.t = 5.0 + 12.0  # loops: 12 s is position 200 again
    assert np.array_equal(fs.latest(50)[:, 0], np.arange(150, 200))
    clock.t = 5.0 + 10.5  # position 50: the newest 100 samples wrap around the end
    want = np.concatenate([np.arange(950, 1000), np.arange(0, 50)])
    assert np.array_equal(fs.latest(100)[:, 0], want)


def test_file_source_advances_with_time():
    samples = np.random.default_rng(0).standard_normal((4000, 4)).astype(np.float32)
    clock = FakeClock()
    fs = FileSource(samples, 1000, clock)
    clock.t = 1.0
    a = fs.latest(100)
    clock.t = 1.5
    b = fs.latest(100)
    assert a.dtype == np.float32 and not np.array_equal(a, b)
    assert np.array_equal(b, samples[1400:1500])


# --- App ------------------------------------------------------------------------------


def test_initial_state_and_set_mode(cfg):
    clock = FakeClock()
    app = App(cfg, talker_arrays(cfg, clock), Sender())
    assert isinstance(app.state, State) and app.state.mode == cfg.service.mode
    with pytest.raises(ValueError):
        app.set_mode("disco")
    for m in MODES:
        app.set_mode(m)  # none of these raises
    app.set_mode("locate")
    clock.t = 0.5
    assert app.step(0.5).mode == "locate" and app.state.mode == "locate"


def run_steps(app, clock, times):
    states = []
    for t in times:
        clock.t = t
        states.append(app.step(t))
    return states


def test_locates_a_talker_from_both_arrays(cfg):
    clock, sender = FakeClock(), Sender()
    app = App(cfg, talker_arrays(cfg, clock), sender)
    app.set_mode("locate")
    quiet = run_steps(app, clock, [0.25, 0.5, 0.75])
    assert all(s.position is None and not s.voice for s in quiet)
    assert all(b is None for s in quiet for b in s.bearings.values())
    talk = run_steps(app, clock, [1.5, 1.6, 1.7, 1.8, 1.9])
    last = talk[-1]
    assert last.voice and set(last.bearings) == {"kinect", "eye"}
    assert all(b is not None for b in last.bearings.values())
    assert last.position is not None
    assert np.linalg.norm(np.array(last.position) - SRC) < 0.5
    assert set(last.sharpness) == {"kinect", "eye"}
    assert len(last.levels) == len(cfg.audio.music_edges()) - 1
    assert app.state is last or app.state.position == last.position


def test_every_step_sends_one_frame_under_the_cap(cfg):
    cfg = with_leds(cfg, max_current_a=0.5)  # idle alone is 0.3 A: the cap bites on bars
    clock, sender = FakeClock(), Sender()
    app = App(cfg, talker_arrays(cfg, clock), sender)
    app.set_mode("music")
    times = [0.25, 0.5, 0.75, 1.5, 1.6, 1.7, 1.8]
    run_steps(app, clock, times)
    assert len(sender.frames) == len(times)
    for f in sender.frames:
        assert f.shape == (cfg.leds.count, 3) and f.dtype == np.uint8
        cur = leds.estimate_current_a(f, cfg.leds.ma_per_channel, cfg.leds.idle_ma_per_led)
        assert cur <= 0.5 + 1e-9
    assert max(int(f.max()) for f in sender.frames) > 0  # not simply dark


def test_brightness_scales_the_frame_before_the_cap(cfg):
    clock, sender = FakeClock(), Sender()
    app = App(with_leds(cfg, brightness=0.5), talker_arrays(cfg, clock), sender)
    app.set_mode("markers")
    run_steps(app, clock, [0.5])
    assert sender.frames[0][0, 0] in (127, 128) and sender.frames[0][0, 1] == 0


def test_off_mode_sends_black(cfg):
    clock, sender = FakeClock(), Sender()
    app = App(cfg, talker_arrays(cfg, clock), sender)
    app.set_mode("off")
    run_steps(app, clock, [0.5, 1.5])
    assert all(not f.any() for f in sender.frames)


def test_run_steps_until_stopped(cfg):
    sender = Sender()
    sources = talker_arrays(cfg, time.monotonic)
    app = App(cfg, sources, sender)
    stop = threading.Event()
    th = threading.Thread(target=app.run, args=(stop,))
    th.start()
    time.sleep(0.5)
    stop.set()
    th.join(timeout=3)
    assert not th.is_alive()
    assert 3 <= len(sender.frames) <= 40  # fps 40 for about 0.5 s, never a runaway loop
