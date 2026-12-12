"""Tonal peak tracker, its drive of the wave/bloom fields, and the clap hold for the music bars."""

import numpy as np
import pytest

from ledroom import peaks, wave
from ledroom.app import App, FileSource
from ledroom.peaks import PeakDetector

RATE, BLOCK = 16000, 1024
RNG = np.random.default_rng(0)


def _t(n: int) -> np.ndarray:
    return np.arange(n) / RATE


def _tones(freqs, n: int, amp: float = 0.12) -> np.ndarray:
    return sum(amp * np.sin(2 * np.pi * f * _t(n)) for f in freqs)


def _run(signal: np.ndarray, hop: int = BLOCK, det: PeakDetector | None = None, prime: int = 4):
    """Feed consecutive blocks (after `prime` silent ones); return the list of Peak lists."""
    det = det or PeakDetector(RATE, BLOCK)
    sig = np.concatenate([np.zeros(prime * BLOCK), signal])
    return [det.update(sig[i : i + BLOCK], hop / RATE) for i in range(0, len(sig) - BLOCK + 1, hop)]


def _births(steps) -> int:
    return sum(p.born for s in steps for p in s)


def test_chord_gives_one_track_per_note_each_born_once():
    steps = _run(_tones((220.0, 277.2, 330.0, 440.0), 20 * BLOCK))
    assert max(len(s) for s in steps) == 4
    assert _births(steps) == 4
    assert sorted(round(p.freq_hz) for p in steps[-1]) == [220, 277, 330, 440]
    assert all(
        abs(p.freq_hz - f) < 4
        for p, f in zip(sorted(steps[-1]), sorted((220, 277.2, 330, 440)), strict=False)
    )


def test_chord_births_inject_every_note():
    det, field = PeakDetector(RATE, BLOCK), wave.BloomField(300, seed=1)
    for s in _run(_tones((220.0, 277.2, 330.0, 440.0), 20 * BLOCK), det=det):
        field.step(0.064, s)
    assert (
        field.norm() > 3.0 * wave.AMPLITUDE**2 * 0.3 * wave.BLOOM_SIGMA * 2
    )  # four packets, not none


def test_short_noise_burst_gives_no_tracks():
    burst = 0.3 * RNG.standard_normal(RATE // 10)  # 100 ms
    steps = _run(np.concatenate([burst, np.zeros(8 * BLOCK)]), hop=512)
    assert max(len(s) for s in steps) == 0


def test_continuous_noise_gives_no_tracks():
    steps = _run(0.3 * RNG.standard_normal(RATE * 20), hop=512)  # 20 s, ~600 blocks
    assert _births(steps) == 0 and max(len(s) for s in steps) == 0


def test_single_block_tone_is_not_a_track():
    sig = np.concatenate([_tones((500.0,), BLOCK), np.zeros(8 * BLOCK)])
    assert max(len(s) for s in _run(sig)) == 0
    two = np.concatenate(
        [_tones((500.0,), 3 * BLOCK), np.zeros(8 * BLOCK)]
    )  # present in blocks 1..2
    assert _births(_run(two)) == 1


def test_voice_harmonics_with_vibrato_give_at_least_six_tracks():
    n = 40 * 512
    f0 = 150.0 * (1.0 + 0.01 * np.sin(2 * np.pi * 5.0 * _t(n)))
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    voice = sum(0.1 / np.sqrt(h) * np.sin(h * phase) for h in range(1, 9))
    steps = _run(voice, hop=512)
    assert max(len(s) for s in steps[8:]) >= 6
    assert min(len(s) for s in steps[12:]) >= 6


def test_held_note_is_one_track_and_a_restruck_note_is_a_new_one():
    tone = _tones((440.0,), 6 * BLOCK)
    steps = _run(np.concatenate([tone, np.zeros(4 * BLOCK), tone, np.zeros(2 * BLOCK)]))
    assert _births(steps) == 2


def test_track_cap_and_levels():
    freqs = [150.0 * 1.25**i for i in range(16)]  # 16 notes
    steps = _run(_tones(freqs, 12 * BLOCK, amp=0.04))
    assert max(len(s) for s in steps) <= peaks.MAX_TRACKS
    assert all(0.0 <= p.level <= 1.0 for s in steps for p in s)


def test_bloom_packet_position_matches_log_frequency():
    for hz in (100.0, 440.0, 1500.0, 3800.0):
        det, field = PeakDetector(RATE, BLOCK), wave.BloomField(300, seed=2)
        for s in _run(_tones((hz,), 6 * BLOCK), det=det):
            field.step(0.064, s)
        total = field.psi.sum(axis=0)
        # Packets have spread for a few steps; compare the density centroid to the mapping.
        p = np.abs(total) ** 2
        centre = float((p * field._x).sum() / p.sum()) * 300
        expect = (0.1 + 0.8 * np.log(hz / 80.0) / np.log(50.0)) * 300
        assert abs(centre - expect) <= 2.0, (hz, centre, expect)


# --- clap hold in the music bars ------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class _Sender:
    def send(self, rgb):
        pass


def _clap_run(cfg, burst: np.ndarray):
    """Steady chord, then `burst` at t = 1.0 s; returns the State of every 25 ms step."""
    n = 2 * RATE
    sig = _tones((220.0, 330.0, 440.0), n, amp=0.05) + 1e-4 * RNG.standard_normal(n)
    sig[RATE : RATE + len(burst)] += burst
    clock = _Clock()
    src = {
        a.name: FileSource(np.tile(sig[:, None], (1, 4)).astype(np.float32), RATE, clock)
        for a in cfg.arrays
    }
    app = App(cfg, src, _Sender(), clock=clock)
    out = []
    for k in range(1, 80):
        clock.t = k * 0.025
        out.append(app.step(clock.t))
    return out


def test_clap_holds_music_bars_and_reports_flatness_peak(cfg):
    states = _clap_run(cfg, 0.5 * RNG.standard_normal(RATE // 10))
    i = next(k for k, s in enumerate(states) if s.onset and s.updated >= 1.0 - 1e-9)
    assert states[i].flatness_peak >= cfg.audio.clap_flatness
    before = states[i - 1].levels
    for s in states[i : i + 4]:  # 4 steps = 100 ms < 120 ms hold
        assert s.levels == before


def test_tonal_onset_does_not_hold_bars(cfg):
    states = _clap_run(cfg, 0.4 * np.sin(2 * np.pi * 1200 * _t(RATE // 10)))
    onset = [s for s in states if s.onset and s.updated >= 1.0 - 1e-9]
    assert onset and onset[0].flatness_peak < cfg.audio.clap_flatness
    i = states.index(onset[0])
    assert any(s.levels != states[i - 1].levels for s in states[i : i + 4])


def test_state_exposes_peaks(cfg):
    states = _clap_run(cfg, np.zeros(10))
    assert any(s.peaks for s in states[-20:])
    hz, level = states[-1].peaks[0]
    assert 80.0 <= hz <= 4000.0 and 0.0 <= level <= 1.0


@pytest.mark.parametrize("cls", (wave.WaveField, wave.BloomField))
def test_detector_plus_field_step_is_fast(cls):
    import time

    det, field = PeakDetector(RATE, BLOCK), cls(300, seed=3)
    sig = _tones((220.0, 330.0, 440.0), 30 * BLOCK)
    t0, n = time.perf_counter(), 0
    for s in _run(sig, det=det):
        field.step(0.025, s)
        field.render()
        n += 1
    assert (time.perf_counter() - t0) / n < 0.01
