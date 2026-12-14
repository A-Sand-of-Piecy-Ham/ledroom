# ledroom

Audio-reactive room LEDs with microphone-array speaker localization (CS 437
final project). The app reads two USB microphone arrays, estimates the
direction of a speaker, and drives a WLED strip over DDP.

Using it (modes, controls, API, CLI, scripts, troubleshooting):
[docs/USER_GUIDE.md](docs/USER_GUIDE.md). Calibrating the room:
[docs/CAMERA_CALIBRATION.md](docs/CAMERA_CALIBRATION.md).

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
2. Update the code: `git pull --ff-only` in `/home/user/ledroom` on the Pi (see
   [Developing on the Pi](#developing-on-the-pi)), then
   `sudo systemctl restart ledroom`. The rsync route (`scripts/deploy-pi`) is
   retired since 2026-12-12; do not use it, it would overwrite the checkout
   with files that are not in git.
3. Logs: `journalctl -u ledroom -f`. Status: `systemctl status ledroom`.

## Developing on the Pi

Since 2026-12-12 `/home/user/ledroom` on the Pi is a git clone of
`https://github.com/A-Sand-of-Piecy-Ham/ledroom` (branch `frame/ledroom`), not
an rsync copy. Claude Code sessions can run there directly:
`ssh user@smallpi`, `cd ~/ledroom`, `claude`.

- Services run from that directory: `ledroom` (`.venv/bin/ledroom run`),
  `kinect-bridge` and `motion-watch` (system python, `scripts/`). Restart one
  after a code change: `sudo systemctl restart ledroom`. Status:
  `curl localhost:8437/api/status`.
- Machine-local files are untracked or ignored and stay on the Pi:
  `config/room.toml`, `config/survey.toml`, `config/cameras/`,
  `config/led_map.*`, `models/`, `.venv`. A `git pull` does not touch them.
- Work on a branch in a worktree, as on the PC (`AGENTS.md`); do not commit on
  `frame/ledroom`.
- Pushing needs credentials. The Pi's SSH key is a deploy key scoped to another
  repository, and the clone uses https without a stored token, so a push from
  the Pi fails until the owner adds a credential for this repo (a deploy key
  with write access via a `Host` alias in `~/.ssh/config.local`, or `gh auth
  login`). Until then, pull on the Pi and push from the PC.
- Old rsync copy, kept until the owner deletes it: `/home/user/ledroom.rsync-bak`.
