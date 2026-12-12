"""M15: Kinect Pong: new_game, zone_masks, swing_energy, SwingDetector, step,
render_pong, and the App's pong mode with a fake depth source. No Kinect."""

import numpy as np
import pytest

from ledroom import pong
from ledroom.app import App, FileSource, render
from ledroom.pong import PongState

N = 300


def S(**kw):
    kw.setdefault("ball", 100.0)
    kw.setdefault("vel", 0.0)
    return PongState(**kw)


def go(state, dt=0.1, left=False, right=False, count=N):
    return pong.step(state, dt, left, right, count)


# --- new_game / zone_masks / swing_energy ---------------------------------------------


def test_new_game_is_a_serve_from_the_centre():
    g = pong.new_game(N)
    assert g.ball == 149.5 and g.vel == 0 and g.scores == (0, 0)
    assert g.serve_timer == pong.SERVE_DELAY_S and g.serve_dir == 1 and g.miss_side is None


def test_zone_masks_split_the_image_and_flip():
    left, right = pong.zone_masks()
    assert left.shape == right.shape == (480, 640) and left.dtype == right.dtype == bool
    assert left[:, :256].all() and not left[:, 256:].any()
    assert right[:, 384:].all() and not right[:, :384].any()
    fl, fr = pong.zone_masks(flip=True)
    assert np.array_equal(fl, right) and np.array_equal(fr, left)
    small_l, small_r = pong.zone_masks((10, 20), split=0.25)
    assert small_l[:, :5].all() and small_l.sum() == 50 and small_r[:, 15:].all()


def _depth(v=2000):
    return np.full((480, 640), v, np.uint16)


def test_swing_energy_is_the_mean_change_in_the_zone():
    left, right = pong.zone_masks()
    prev, cur = _depth(), _depth()
    cur[:, :100] = 2100  # inside the left zone only
    assert pong.swing_energy(prev, cur, left) == pytest.approx(100.0 * 100 / 256)
    assert pong.swing_energy(prev, cur, right) == 0.0
    assert pong.swing_energy(prev, prev, left) == 0.0


def test_swing_energy_no_wraparound_and_invalid_pixels_ignored():
    left, _ = pong.zone_masks()
    assert pong.swing_energy(_depth(2100), _depth(2000), left) == pytest.approx(100.0)
    prev, cur = _depth(), _depth(2100)
    cur[:, :128] = 0  # no reading
    prev[:, 128:192] = 4000  # beyond far_mm in the previous frame
    assert pong.swing_energy(prev, cur, left) == pytest.approx(100.0)
    assert pong.swing_energy(_depth(0), _depth(0), left) == 0.0  # nothing valid
    assert pong.swing_energy(_depth(500), _depth(600), left) == pytest.approx(100.0)  # inclusive
    assert pong.swing_energy(_depth(3500), _depth(3400), left) == pytest.approx(100.0)
    assert pong.swing_energy(_depth(3500), _depth(3600), left) == 0.0


def test_swing_detector_has_a_floor_and_adapts():
    det = pong.SwingDetector(k=3.0, min_energy=8.0, history=10)
    assert [det.update(1.0) for _ in range(10)] == [False] * 10
    assert det.update(10.0) is True  # median 1: max(3, 8) = 8
    for _ in range(10):
        det.update(10.0)  # the room is busy now
    assert det.update(25.0) is False  # 3 x median 10 = 30
    assert det.update(40.0) is True
    assert pong.SwingDetector().update(5.0) is False  # no history: floor only
    assert pong.SwingDetector().update(50.0) is True


# --- step -----------------------------------------------------------------------------


def test_ball_moves_by_vel_dt():
    s = go(S(ball=100.0, vel=50.0))
    assert s.ball == pytest.approx(105.0) and s.vel == 50.0


def test_serve_waits_then_launches_toward_serve_dir():
    s = S(ball=149.5, serve_timer=2.0, serve_dir=-1)
    s = go(s, 1.5)
    assert s.serve_timer == pytest.approx(0.5) and s.vel == 0 and s.ball == 149.5
    s = go(s, 0.6)
    assert s.serve_timer == 0 and s.vel == -pong.SERVE_SPEED and s.ball == 149.5
    assert go(s, 0.1).ball == pytest.approx(149.5 - 8.0)


def test_left_swing_returns_a_ball_in_the_zone_moving_toward_the_player():
    s = go(S(ball=30.0, vel=-100.0), left=True)
    assert s.vel == pytest.approx(100.0 * pong.RETURN_GAIN)
    assert s.ball == pytest.approx(30.0 + 10.8)


def test_right_swing_returns_symmetrically():
    s = go(S(ball=270.0, vel=100.0), right=True)
    assert s.vel == pytest.approx(-100.0 * pong.RETURN_GAIN)
    assert s.ball == pytest.approx(270.0 - 10.8)


@pytest.mark.parametrize(
    "ball, vel, left, right",
    [
        (60.0, -100.0, True, False),  # outside the zone (ball >= 40)
        (30.0, 100.0, True, False),  # moving away from the player
        (30.0, -100.0, False, True),  # the other player's swing
        (30.0, -100.0, False, False),  # nobody swung
        (240.0, 100.0, False, True),  # right zone starts above 259
    ],
)
def test_a_swing_that_does_not_count_changes_nothing(ball, vel, left, right):
    s = go(S(ball=ball, vel=vel), left=left, right=right)
    assert s.vel == vel and s.ball == pytest.approx(ball + vel * 0.1)


def test_return_speed_is_capped():
    s = go(S(ball=30.0, vel=-290.0), left=True)
    assert s.vel == pong.MAX_SPEED and s.ball == pytest.approx(60.0)
    s = go(S(ball=270.0, vel=290.0), right=True)
    assert s.vel == -pong.MAX_SPEED


def test_swing_is_applied_before_the_move_and_the_miss_check():
    s = go(S(ball=1.0, vel=-100.0), left=True)  # would cross 0 this step without the return
    assert s.scores == (0, 0) and s.vel > 0 and s.ball == pytest.approx(11.8)


def test_a_miss_scores_for_the_other_side_and_reserves_toward_the_loser():
    s = go(S(ball=5.0, vel=-100.0))  # left misses
    assert s.scores == (0, 1) and s.miss_side == 0 and s.miss_age == 0.0
    assert s.ball == 149.5 and s.vel == 0 and s.serve_timer == pong.SERVE_DELAY_S
    assert s.serve_dir == -1
    s = go(S(ball=295.0, vel=100.0, scores=(2, 3)))  # right misses
    assert s.scores == (3, 3) and s.miss_side == 1 and s.serve_dir == 1


def test_miss_age_advances_and_the_old_state_is_untouched():
    s0 = go(S(ball=5.0, vel=-100.0))
    s1 = go(s0, 0.25)
    assert s1.miss_age == pytest.approx(0.25) and s0.miss_age == 0.0
    with pytest.raises(AttributeError):
        s0.ball = 1.0  # frozen


def test_zero_dt_changes_nothing():
    s = S(ball=30.0, vel=-100.0, scores=(1, 1))
    assert go(s, 0.0, left=True) == s


def test_with_no_swings_the_first_serve_scores_for_the_left():
    s = pong.new_game(N)
    for _ in range(500):  # 10 s at 50 fps
        s = pong.step(s, 0.02, False, False, N)
    assert s.scores[0] >= 1 and s.scores[1] == 0 and s.miss_side == 1


def test_perfect_players_rally_without_scoring_and_speed_stays_capped():
    s = pong.new_game(N)
    top = 0.0
    for _ in range(3000):  # 60 s
        in_left = s.ball < pong.ZONE_LEDS and s.vel < 0
        in_right = s.ball > N - 1 - pong.ZONE_LEDS and s.vel > 0
        s = pong.step(s, 0.02, in_left, in_right, N)
        top = max(top, abs(s.vel))
    assert s.scores == (0, 0) and top == pong.MAX_SPEED


# --- render_pong ----------------------------------------------------------------------


def test_render_a_fresh_serve():
    out = pong.render_pong(pong.new_game(N), N)
    assert out.shape == (N, 3) and out.dtype == np.uint8
    assert tuple(out[5]) == pong.TINT_LEFT and tuple(out[290]) == pong.TINT_RIGHT
    assert not out[100].any()
    lit = [i for i in range(N) if tuple(out[i]) == pong.BALL_COLOR]
    assert lit == [int(round(149.5))]


def test_render_ball_tail_trails_behind():
    out = pong.render_pong(S(ball=100.0, vel=50.0), N)
    assert tuple(out[100]) == pong.BALL_COLOR
    assert out[99, 0] == pytest.approx(255 * (1 - 1 / 9), abs=1) and out[99].min() == out[99].max()
    assert out[92, 0] == pytest.approx(255 * (1 - 8 / 9), abs=1) and not out[91].any()
    assert not out[101].any()
    back = pong.render_pong(S(ball=100.0, vel=-50.0), N)
    assert back[101].any() and not back[99].any()


def test_render_scores_as_dots_from_each_end():
    out = pong.render_pong(S(scores=(2, 1)), N)
    assert tuple(out[1]) == pong.DOT_LEFT and tuple(out[3]) == pong.DOT_LEFT
    assert tuple(out[5]) == pong.TINT_LEFT
    assert tuple(out[N - 2]) == pong.DOT_RIGHT and tuple(out[N - 4]) == pong.TINT_RIGHT
    many = pong.render_pong(S(scores=(20, 0)), N)
    assert tuple(many[17]) == pong.DOT_LEFT and tuple(many[19]) == pong.TINT_LEFT


def test_render_miss_flash_fades_on_the_losers_side():
    out = pong.render_pong(S(miss_side=0, miss_age=0.25), N)
    assert out[20, 0] == pytest.approx(255 * 0.5, abs=1) and out[20, 1:].max() == 0
    assert tuple(out[290]) == pong.TINT_RIGHT
    out = pong.render_pong(S(miss_side=1, miss_age=0.0), N)
    assert tuple(out[280]) == pong.MISS_COLOR
    done = pong.render_pong(S(miss_side=0, miss_age=pong.MISS_FLASH_S), N)
    assert tuple(done[20]) == pong.TINT_LEFT


def test_render_clips_a_ball_off_the_strip():
    assert tuple(pong.render_pong(S(ball=-3.0), N)[0]) == pong.BALL_COLOR
    assert tuple(pong.render_pong(S(ball=400.0), N)[N - 1]) == pong.BALL_COLOR


# --- the mode -------------------------------------------------------------------------


def _xy(n):
    return np.stack([np.linspace(0, 5, n), np.zeros(n)], axis=1)


def test_render_pong_mode_uses_the_state_or_a_fresh_serve():
    n = 60
    st = S(ball=20.0, vel=30.0, scores=(1, 0))
    out = render("pong", 0.0, [0.1] * 7, 0.0, None, _xy(n), pong_state=st)
    assert np.array_equal(out, pong.render_pong(st, n))
    out = render("pong", 0.0, [0.1] * 7, 0.0, None, _xy(n))
    assert np.array_equal(out, pong.render_pong(pong.new_game(n), n))


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class Sender:
    def __init__(self):
        self.frames = []

    def send(self, rgb):
        self.frames.append(rgb.copy())


class FakeDepth:
    def __init__(self, frames):
        self.frames, self.closed, self.reads = list(frames), False, 0

    def read(self):
        self.reads += 1
        return self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]

    def close(self):
        self.closed = True


def _pong_app(cfg, factory):
    clock, sender = Clock(), Sender()
    srcs = {
        a.name: FileSource(np.zeros((16000, len(a.mic_x)), np.float32), cfg.audio.rate, clock)
        for a in cfg.arrays
    }
    app = App(cfg, srcs, sender, clock=clock, depth_factory=factory)
    app.set_mode("pong")
    return app, clock, sender


def _run(app, clock, n, dt=0.025):
    for i in range(n):
        clock.t = (i + 1) * dt
        app.step(clock.t)


def test_a_swing_in_the_depth_image_returns_the_ball(cfg):
    still, hit = _depth(), _depth()
    hit[:, :100] = 2300  # a big change in the left zone
    fake = FakeDepth([still, still, still, hit])
    app, clock, sender = _pong_app(cfg, lambda: fake)
    app._pong = S(ball=20.0, vel=-60.0)  # the ball is about to be missed
    _run(app, clock, 3)
    assert app._pong.vel < 0 and app._pong.scores == (0, 0)  # no swing yet
    _run(app, clock, 1)  # restarts the clock at 0.025: fine, dt is small
    assert app._pong.vel > 0  # returned
    assert fake.reads == 4 and sender.frames[-1].shape == (cfg.leds.count, 3)
    app.close()
    assert fake.closed
    app.close()  # safe twice


def test_pong_without_a_kinect_still_plays_a_game(cfg):
    calls = []

    def factory():
        calls.append(1)
        raise OSError("no kinect")

    app, clock, sender = _pong_app(cfg, factory)
    _run(app, clock, 120)  # 3 s: the serve starts and the ball moves
    assert calls == [1]  # tried once
    assert app._pong is not None and app._pong.vel != 0 or app._pong.scores != (0, 0)
    assert len(sender.frames) == 120
    app.close()


def _depth(v=2000):
    return np.full((480, 640), v, np.uint16)
