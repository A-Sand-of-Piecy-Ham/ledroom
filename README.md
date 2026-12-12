# ledroom

Audio-reactive room LEDs with microphone-array speaker localization (CS 437
final project). The app reads two USB microphone arrays, estimates the
direction of a speaker, and drives a WLED strip over DDP.

## Run locally

    uv sync --extra capture      # capture needs sounddevice and PortAudio
    cp config/room.example.toml config/room.toml
    uv run ledroom run           # or: uv run ledroom run --replay DIR

Tests and replay run without the capture extra or PortAudio.

## Deploy

The Pi (`user@smallpi`) runs the app at boot under systemd and restarts it on
failure.

1. Once, on the Pi: put `config/room.toml` at `/home/user/ledroom/config/room.toml`
   (copy it from `config/room.example.toml` and fill in the room).
2. From this machine: `scripts/deploy-pi`. It copies the tree, installs the
   package into `/home/user/ledroom/.venv`, installs `deploy/ledroom.service`
   to `/etc/systemd/system`, and restarts the service. `config/room.toml` on
   the Pi is left alone. Set `LEDROOM_HOST` to deploy to another host.
3. Logs: `journalctl -u ledroom -f`. Status: `systemctl status ledroom`.
