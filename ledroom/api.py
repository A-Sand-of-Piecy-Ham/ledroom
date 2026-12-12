"""HTTP status and control API with a small live dashboard. Stubs for M7.

Standard library only (http.server), so the Pi needs nothing extra.

Routes:
    GET  /             ledroom/static/index.html (the dashboard)
    GET  /api/status   State.to_dict() as JSON
    GET  /api/config   {"modes": [...], "arrays": [{name, position, facing_deg}],
                        "leds": {"count", "path"}}  (for drawing the room)
    POST /api/mode     body {"mode": "<one of MODES>"} -> 200 {"mode": ...};
                       400 {"error": ...} for a bad body or unknown mode
    anything else      404 {"error": "not found"}
"""

from __future__ import annotations

from collections.abc import Callable
from http.server import ThreadingHTTPServer

from .app import State
from .config import Config


def make_server(
    host: str,
    port: int,
    cfg: Config,
    get_state: Callable[[], State],
    set_mode: Callable[[str], None],
) -> ThreadingHTTPServer:
    """Build (not start) the server. port 0 picks a free port (tests use this).

    set_mode raises ValueError for an unknown mode; the handler turns that into 400.
    The caller runs serve_forever() in a thread and shutdown() to stop.
    """
    raise NotImplementedError("M7: make_server")
