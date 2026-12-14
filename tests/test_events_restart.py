"""GET /api/events after a service restart: a client's stale `after` id is clamped.

EventLog ids restart at 0 with the service, while hal_voice keeps the last id it
saw. Without the clamp it would miss every HAL trigger until the new ids passed
the old one (seen on the Pi, 2026-12-13).
"""

import threading
import urllib.request

from ledroom.api import make_server
from ledroom.app import State


class FakeEvents:
    last_id = 2

    def __init__(self):
        self.calls = []

    def wait(self, after, timeout):
        self.calls.append(after)
        return None


def test_stale_after_is_clamped_to_last_id(cfg):
    events = FakeEvents()
    srv = make_server(
        "127.0.0.1", 0, cfg, State, lambda m: None, events=events, event_timeout_s=0.01
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/api/events"
    try:
        for after in (40, 1):
            with urllib.request.urlopen(f"{base}?after={after}", timeout=5) as r:
                assert r.status == 204
        assert events.calls == [2, 1]  # 40 is from before the restart; 1 is still valid
    finally:
        srv.shutdown()
