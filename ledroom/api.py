"""HTTP status and control API with a small live dashboard.

Standard library only (http.server), so the Pi needs nothing extra.

Routes:
    GET  /             ledroom/static/index.html (the dashboard)
    GET  /touch        ledroom/static/touch.html (M16: the 480x320 wall panel)
    GET  /api/status   State.to_dict() as JSON
    GET  /api/config   {"modes": [...], "arrays": [{name, position, facing_deg}],
                        "leds": {"count", "path"}}  (for drawing the room)
    POST /api/mode     body {"mode": "<one of MODES>"} -> 200 {"mode": ...};
                       400 {"error": ...} for a bad body or unknown mode
    POST /api/hal      (M13) only when make_server got trigger_hal: calls it,
                       202 {"hal": true}; with no trigger_hal it is a 404
    GET  /api/events   (M14) only when make_server got events: long-poll,
                       ?after=ID (default events.last_id, so a new client does not
                       replay old ones). events.wait(after, event_timeout_s):
                       200 {"event": name, "id": n}, or 204 with no body on timeout
    anything else      404 {"error": "not found"}
"""

from __future__ import annotations

import json
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .app import MODES, State
from .config import Config

_STATIC_DIR = Path(__file__).resolve().parent / "static"


def make_server(
    host: str,
    port: int,
    cfg: Config,
    get_state: Callable[[], State],
    set_mode: Callable[[str], None],
    *,
    trigger_hal: Callable[[], None] | None = None,
    events=None,
    event_timeout_s: float = 30.0,
    led_xy=None,
) -> ThreadingHTTPServer:
    """Build (not start) the server. port 0 picks a free port (tests use this).

    trigger_hal (App.trigger_hal) and events (voice.EventLog, or anything with
    last_id and wait(after_id, timeout_s)) switch on the two routes above.

    led_xy ((count, 2) room metres, App.led_xy) adds leds.xy to /api/config so the
    plan draws the LEDs where the effects place them (the camera map when set).

    set_mode raises ValueError for an unknown mode; the handler turns that into 400.
    The caller runs serve_forever() in a thread and shutdown() to stop.
    """
    index = (_STATIC_DIR / "index.html").read_bytes()
    touch = (_STATIC_DIR / "touch.html").read_bytes()
    config_doc = {
        "modes": list(MODES),
        "arrays": [
            {"name": a.name, "position": list(a.position), "facing_deg": a.facing_deg}
            for a in cfg.arrays
        ],
        "leds": {"count": cfg.leds.count, "path": [list(p) for p in cfg.leds.path]},
    }
    if led_xy is not None:
        config_doc["leds"]["xy"] = [[round(float(x), 3), round(float(y), 3)] for x, y in led_xy]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/":
                self._send(200, "text/html; charset=utf-8", index)
            elif path == "/touch":
                self._send(200, "text/html; charset=utf-8", touch)
            elif path == "/api/status":
                self._json(200, get_state().to_dict())
            elif path == "/api/config":
                self._json(200, config_doc)
            elif path == "/api/events" and events is not None:
                try:
                    after = int(parse_qs(urlsplit(self.path).query)["after"][0])
                except (KeyError, IndexError, ValueError):
                    after = events.last_id  # a new client does not replay old events
                # Ids restart at 0 when the service restarts; a client still holding
                # an id from before would otherwise wait until the new ids pass it.
                after = min(after, events.last_id)
                found = events.wait(after, event_timeout_s)
                if found is None:
                    self._send(204, "application/json", b"")
                else:
                    self._json(200, {"event": found[0], "id": found[1]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if urlsplit(self.path).path == "/api/hal" and trigger_hal is not None:
                trigger_hal()
                self._json(202, {"hal": True})
                return
            if urlsplit(self.path).path != "/api/mode":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length < 0:
                    raise ValueError("negative Content-Length")
                body = json.loads(self.rfile.read(length))
            except ValueError as e:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
                self._json(400, {"error": f"bad body: {e}"})
                return
            if not isinstance(body, dict) or not isinstance(body.get("mode"), str):
                self._json(400, {"error": 'body must be {"mode": "<string>"}'})
                return
            mode = body["mode"]
            try:
                set_mode(mode)
            except ValueError:
                self._json(400, {"error": f"unknown mode: {mode}"})
                return
            self._json(200, {"mode": mode})

        def _json(self, code: int, obj: object) -> None:
            self._send(code, "application/json", json.dumps(obj).encode())

        def _send(self, code: int, ctype: str, data: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass  # the dashboard polls several times a second; keep the service log quiet

    return ThreadingHTTPServer((host, port), Handler)
