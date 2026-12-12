"""M0: the frame's own code (config, DDP, markers, sim). Must pass on the bare frame."""

import socket

import numpy as np
import pytest

from ledroom import ddp, effects, sim
from ledroom.config import load_config, parse_config

RATE = 16000


# --- config ---------------------------------------------------------------------------


def _minimal() -> dict:
    return {
        "leds": {"host": "h"},
        "array": [
            {
                "name": "a",
                "device": "d",
                "dtype": "int16",
                "mic_x": [-0.01, 0.01],
                "position": [1, 2],
                "facing_deg": 90,
            }
        ],
    }


def test_example_config_loads(cfg):
    assert [a.name for a in cfg.arrays] == ["kinect", "eye"]
    assert cfg.leds.host == "wled.local"
    assert cfg.leds.count == 300
    assert cfg.arrays[0].dtype == "int32" and cfg.arrays[1].dtype == "int16"
    assert all(len(a.mic_x) == 4 for a in cfg.arrays)


def test_example_config_arrays_are_on_two_walls(cfg):
    # The arrays only see 180 degrees: each must face into the room (a positive
    # component toward the room centre), or a bearing is mirrored.
    centre = np.array([2.5, 2.0])
    for a in cfg.arrays:
        facing = np.array([np.cos(np.radians(a.facing_deg)), np.sin(np.radians(a.facing_deg))])
        assert facing @ (centre - np.array(a.position)) > 0, a.name


def test_defaults_and_types():
    c = parse_config(_minimal())
    assert c.leds.port == 4048 and c.leds.count == 300
    assert c.audio.rate == 16000 and c.service.mode == "music"
    assert c.arrays[0].mic_x == (-0.01, 0.01) and c.arrays[0].position == (1.0, 2.0)
    assert isinstance(c.arrays[0].facing_deg, float)


def test_no_arrays_is_allowed():
    d = _minimal()
    del d["array"]
    assert parse_config(d).arrays == ()


def test_overrides_reach_sections():
    d = _minimal()
    d["leds"].update(count=150, path=[[0, 0], [3, 0]], max_current_a=3.5)
    d["audio"] = {"band_edges_hz": [100, 200, 400]}
    d["service"] = {"api_port": 9000}
    c = parse_config(d)
    assert c.leds.count == 150 and c.leds.path == ((0.0, 0.0), (3.0, 0.0))
    assert c.leds.max_current_a == 3.5
    assert c.audio.band_edges_hz == (100.0, 200.0, 400.0)
    assert c.service.api_port == 9000


@pytest.mark.parametrize(
    "mutate, key",
    [
        (lambda d: d["leds"].pop("host"), "leds.host"),
        (lambda d: d.pop("leds"), "leds.host"),
        (lambda d: d["array"][0].pop("device"), "device"),
        (lambda d: d["array"][0].update(dtype="float32"), "dtype"),
        (lambda d: d["array"][0].update(mic_x=[0.0]), "mic_x"),
        (lambda d: d["array"][0].update(position=[1, 2, 3]), "position"),
        (lambda d: d["leds"].update(count=0), "count"),
        (lambda d: d["leds"].update(path=[[0, 0]]), "path"),
    ],
)
def test_config_errors_name_the_key(mutate, key):
    d = _minimal()
    mutate(d)
    with pytest.raises(ValueError, match=key):
        parse_config(d)


def test_load_config_reads_a_file(tmp_path):
    p = tmp_path / "r.toml"
    p.write_text('[leds]\nhost = "x"\n')
    assert load_config(p).leds.host == "x"


# --- DDP ------------------------------------------------------------------------------


def _frame(n: int) -> np.ndarray:
    return (np.arange(n * 3) % 251).astype(np.uint8).reshape(n, 3)


def _header(pkt: bytes):
    flags, seq, typ, dest, offset, length = ddp._HEADER.unpack(pkt[:10])
    return flags, seq, typ, dest, offset, length


def test_single_packet_header_and_payload():
    rgb = _frame(300)
    (pkt,) = ddp.build_packets(rgb, 3)
    assert _header(pkt) == (0x41, 3, 0x0B, 1, 0, 900)
    assert pkt[10:] == rgb.tobytes()


def test_push_only_on_last_packet():
    pkts = ddp.build_packets(_frame(1200), 1)
    flags = [_header(p)[0] for p in pkts]
    assert flags[:-1] == [0x40] * (len(pkts) - 1) and flags[-1] == 0x41


@pytest.mark.parametrize("n, parts", [(480, 1), (481, 2), (960, 2), (961, 3), (1, 1)])
def test_chunking_past_480_pixels(n, parts):
    rgb = _frame(n)
    pkts = ddp.build_packets(rgb, 1)
    assert len(pkts) == parts
    offsets = [_header(p)[4] for p in pkts]
    assert offsets == [k * 1440 for k in range(parts)]
    assert all(_header(p)[5] == len(p) - 10 <= 1440 for p in pkts)
    assert b"".join(p[10:] for p in pkts) == rgb.tobytes()


def test_empty_frame_still_sends_a_pushing_packet():
    pkts = ddp.build_packets(np.zeros((0, 3), np.uint8), 1)
    assert len(pkts) == 1 and _header(pkts[0])[0] == 0x41 and _header(pkts[0])[5] == 0


@pytest.mark.parametrize("seq", [1, 15])
def test_seq_bounds_accepted(seq):
    assert _header(ddp.build_packets(_frame(2), seq)[0])[1] == seq


@pytest.mark.parametrize("seq", [0, 16, -1])
def test_seq_bounds_rejected(seq):
    with pytest.raises(ValueError):
        ddp.build_packets(_frame(2), seq)


@pytest.mark.parametrize(
    "bad", [np.zeros((4, 4), np.uint8), np.zeros(12, np.uint8), np.zeros((4, 3), np.float32)]
)
def test_bad_frames_rejected(bad):
    with pytest.raises(ValueError):
        ddp.build_packets(bad, 1)


def test_sender_cycles_seq_and_reaches_the_socket():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(2)
    s = ddp.DdpSender("127.0.0.1", rx.getsockname()[1])
    seqs = []
    for _ in range(17):
        s.send(_frame(10))
        pkt, _ = rx.recvfrom(2000)
        seqs.append(_header(pkt)[1])
    s.close()
    rx.close()
    assert seqs[:3] == [1, 2, 3] and seqs[14] == 15 and seqs[15] == 1
    assert all(1 <= q <= 15 for q in seqs)


# --- markers --------------------------------------------------------------------------


def test_markers_pattern():
    m = effects.markers(300)
    assert m.shape == (300, 3) and m.dtype == np.uint8
    assert tuple(m[0]) == effects.MARKER_FIRST
    assert all(tuple(m[i]) == effects.MARKER_50 for i in range(50, 300, 50))
    assert all(tuple(m[i]) == effects.MARKER_10 for i in (10, 20, 30, 40, 60, 110))
    lit = np.flatnonzero(m.any(axis=1))
    assert set(lit) == {0} | set(range(10, 300, 10))


def test_markers_short_strip():
    m = effects.markers(5)
    assert m.shape == (5, 3) and tuple(m[0]) == (255, 0, 0) and not m[1:].any()


# --- sim ------------------------------------------------------------------------------


def test_delays_sign_and_scale():
    x = np.array([-0.03, 0.03])
    d = sim.delays(x, 90.0)
    assert d[0] > 0 > d[1]  # the +x mic hears a positive-theta source first
    assert np.allclose(d, [0.03 / sim.C_SOUND, -0.03 / sim.C_SOUND])
    assert np.allclose(sim.delays(x, 0.0), 0.0)
    assert np.allclose(sim.delays(x, -90.0), -d)


def test_simulate_array_integer_delay_is_a_roll():
    sig = sim.band_noise(1024, RATE, 100, 6000, seed=1)
    d = 2 * sim.C_SOUND / RATE  # a mic offset giving exactly 2 samples at 90 degrees
    out = sim.simulate_array(sig, [-d, 0.0, d], 90.0, RATE)
    assert out.shape == (1024, 3)
    assert np.allclose(out[:, 0], np.roll(sig, 2), atol=1e-9)
    assert np.allclose(out[:, 1], sig, atol=1e-9)
    assert np.allclose(out[:, 2], np.roll(sig, -2), atol=1e-9)


def test_simulate_array_broadside_is_identical_channels():
    sig = sim.band_noise(512, RATE, 100, 6000, seed=2)
    out = sim.simulate_array(sig, [-0.05, 0.0, 0.05], 0.0, RATE)
    assert np.allclose(out, sig[:, None], atol=1e-9)


@pytest.mark.parametrize(
    "src, expect",
    [((1, 0), 0), ((0, 1), -90), ((0, -1), 90), ((1, 1), -45), ((-1, 0), 180)],
)
def test_bearing_from_known_points(src, expect):
    assert sim.bearing_from((0, 0), 0.0, src) == pytest.approx(expect)


def test_bearing_from_uses_array_position_and_facing():
    # Array at (2, 0) facing +y; a source straight ahead is broadside, one at +x is
    # toward the -mic_x end... +mic_x points to facing - 90 = 0 deg (+x), so theta > 0.
    assert sim.bearing_from((2, 0), 90.0, (2, 5)) == pytest.approx(0.0)
    assert sim.bearing_from((2, 0), 90.0, (5, 0)) == pytest.approx(90.0)
    assert sim.bearing_from((2, 0), 90.0, (-1, 0)) == pytest.approx(-90.0)


def test_bearing_from_range():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, s = rng.uniform(-5, 5, 2), rng.uniform(-5, 5, 2)
        th = sim.bearing_from(a, rng.uniform(-360, 360), s)
        assert -180.0 < th <= 180.0


def test_band_noise_unit_rms_and_band_limited():
    x = sim.band_noise(4096, RATE, 300, 3400, seed=3)
    assert np.sqrt(np.mean(x**2)) == pytest.approx(1.0)
    f = np.fft.rfftfreq(4096, 1 / RATE)
    p = np.abs(np.fft.rfft(x)) ** 2
    assert p[(f < 300) | (f > 3400)].sum() < 1e-12 * p.sum()
    assert not np.array_equal(x, sim.band_noise(4096, RATE, 300, 3400, seed=4))
    assert np.array_equal(x, sim.band_noise(4096, RATE, 300, 3400, seed=3))


def test_stubs_are_importable():
    # The CLI imports these lazily; their absence would crash a subcommand.
    from ledroom import app, classify

    assert callable(app.run_doa_monitor) and callable(app.run_service)
    assert callable(classify.cli_main)
