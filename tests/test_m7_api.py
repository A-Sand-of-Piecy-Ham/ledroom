"""M7: the HTTP API, served on a free local port in a thread."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from ledroom.api import make_server
from ledroom.app import MODES, State


@pytest.fixture
def server(cfg):
    calls = []
    state = State(
        mode="music",
        fps=39.5,
        levels=[0.1, 0.9],
        onset=True,
        voice=True,
        bearings={"kinect": 12.5, "eye": None},
        sharpness={"kinect": 0.8, "eye": 0.0},
        position=(3.0, 2.0),
        updated=12.0,
    )

    def set_mode(m):
        if m not in MODES:
            raise ValueError(m)
        calls.append(m)

    srv = make_server("127.0.0.1", 0, cfg, lambda: state, set_mode)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    srv.base = f"http://127.0.0.1:{srv.server_address[1]}"
    srv.calls = calls
    srv.state = state
    yield srv
    srv.shutdown()
    srv.server_close()
    th.join(timeout=3)


def fetch(url, data=None, method=None, raw=False):
    body = (
        data if isinstance(data, bytes) else (None if data is None else json.dumps(data).encode())
    )
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            code, ctype, text = r.status, r.headers.get("Content-Type", ""), r.read()
    except urllib.error.HTTPError as e:
        code, ctype, text = e.code, e.headers.get("Content-Type", ""), e.read()
    return code, ctype, (text if raw else json.loads(text))


def test_status_is_the_state_as_json(server):
    code, ctype, body = fetch(server.base + "/api/status")
    assert code == 200 and "json" in ctype
    assert set(body) == set(State().to_dict())
    assert body["mode"] == "music" and body["levels"] == [0.1, 0.9]
    assert body["bearings"] == {"kinect": 12.5, "eye": None}
    assert body["position"] == [3.0, 2.0] and body["onset"] is True


def test_status_with_no_position_is_null(cfg):
    srv = make_server("127.0.0.1", 0, cfg, State, lambda m: None)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        _, _, body = fetch(f"http://127.0.0.1:{srv.server_address[1]}/api/status")
        assert body["position"] is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_config_describes_the_room(server, cfg):
    code, _, body = fetch(server.base + "/api/config")
    assert code == 200
    assert body["modes"] == list(MODES)
    assert [a["name"] for a in body["arrays"]] == ["kinect", "eye"]
    for a, c in zip(body["arrays"], cfg.arrays, strict=False):
        assert set(a) >= {"name", "position", "facing_deg"}
        assert a["position"] == list(c.position) and a["facing_deg"] == c.facing_deg
    assert body["leds"]["count"] == cfg.leds.count
    assert body["leds"]["path"] == [list(p) for p in cfg.leds.path]


@pytest.mark.parametrize("mode", MODES)
def test_post_mode_accepts_every_mode(server, mode):
    code, _, body = fetch(server.base + "/api/mode", {"mode": mode})
    assert code == 200 and body == {"mode": mode}
    assert server.calls[-1] == mode


@pytest.mark.parametrize(
    "payload",
    [{"mode": "disco"}, {"mode": 3}, {"nope": 1}, [], b"not json", b"", b'{"mode": '],
)
def test_post_mode_rejects_bad_requests(server, payload):
    code, ctype, body = fetch(server.base + "/api/mode", payload)
    assert code == 400 and "json" in ctype and "error" in body
    assert server.calls == []


def test_unknown_paths_are_404(server):
    for path in ("/nope", "/api", "/api/status/extra", "/index.htm"):
        code, ctype, body = fetch(server.base + path)
        assert code == 404 and body == {"error": "not found"}, path
    code, _, body = fetch(server.base + "/api/nothing", {"x": 1})
    assert code == 404 and body == {"error": "not found"}


def test_wrong_method_on_a_known_path_is_not_a_success(server):
    code, _, _ = fetch(server.base + "/api/mode")  # GET
    assert code in (404, 405)
    code, _, _ = fetch(server.base + "/api/status", {"x": 1})  # POST
    assert code in (404, 405)


def test_root_serves_the_dashboard_html(server):
    code, ctype, body = fetch(server.base + "/", raw=True)
    text = body.decode("utf-8")
    assert code == 200 and ctype.startswith("text/html")
    assert "<html" in text.lower() and "/api/status" in text and "/api/mode" in text


def test_touch_serves_the_wall_panel_html(server):
    """M16: the kiosk page uses the same API as the dashboard and nothing else."""
    code, ctype, body = fetch(server.base + "/touch", raw=True)
    text = body.decode("utf-8")
    assert code == 200 and ctype.startswith("text/html")
    for route in ("/api/config", "/api/status", "/api/mode", "/api/hal"):
        assert route in text


def test_port_zero_picks_a_free_port_each_time(server, cfg):
    other = make_server("127.0.0.1", 0, cfg, State, lambda m: None)
    try:
        assert other.server_address[1] != server.server_address[1]
    finally:
        other.server_close()
