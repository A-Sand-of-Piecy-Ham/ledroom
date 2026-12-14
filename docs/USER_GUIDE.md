# ledroom user guide

How to use the room once it is installed. Install and deploy are in the
[README](../README.md); calibrating the room from the cameras is in
[CAMERA_CALIBRATION.md](CAMERA_CALIBRATION.md). Commands run on the Pi
(`ssh user@smallpi`, `cd ~/ledroom`) unless they say otherwise.

## What runs

| Service | What it does | Restart |
|---|---|---|
| `ledroom` | Listens to both mic arrays, renders the current mode at 40 fps, sends frames to the WLED by DDP, serves the dashboard and API on port 8437 | `sudo systemctl restart ledroom` |
| `kinect-bridge` | Owns the Kinect camera; shares colour (`/dev/video40`, `/dev/video41`) and depth (shared memory) with the tools below | `sudo systemctl restart kinect-bridge` |
| `motion-watch` | Turns the lights off after 10 min with no motion in the Kinect's view; restores the previous mode on motion, and plays the HAL sequence if the room was still for 20 min | `sudo systemctl restart motion-watch` |

Logs: `journalctl -u ledroom -f`. Quick health check: `curl localhost:8437/api/status`.

## Controls

- **Phone dashboard:** `http://smallpi:8437/` — mode buttons and live status.
- **Wall panel:** the 3.5" touchscreen shows `http://localhost:8437/touch` in a
  Chromium kiosk (`scripts/touch-kiosk`, started from labwc autostart).
- **Clap:** an onset that is not tonal (spectral flatness ≥ `audio.clap_flatness`)
  and at least `audio.clap_jump_db` (15 dB) louder than the previous 100 ms flashes the strip in music and VU modes and briefly freezes the music bars.
  In locate mode any loud sound the arrays agree on moves the spotlight.
- **Voice:** say "claude disable lights" (Vosk, offline). It runs the HAL
  sequence, then returns to the mode that was on. Ignored for 10 s after it fires.
  Mode phrases are in [Voice commands](#voice-commands).

## Voice commands

Say "Claude, <word> mode" to switch the lights. Recognition is offline (Vosk) and
restricted to these phrases, so other speech is ignored.

| Say | Mode |
|---|---|
| "Claude, music mode" | `music` |
| "Claude, locate mode" | `locate` |
| "Claude, both mode" | `both` |
| "Claude, markers mode" | `markers` |
| "Claude, off mode" | `off` |
| "Claude, rainbow mode" | `rainbow` |
| "Claude, chase mode" | `chase` |
| "Claude, wave mode" | `wave` |
| "Claude, bloom mode" | `bloom` |
| "Claude, meter mode" | `vu` (the VU meter) |

"Claude disable lights" still plays the HAL sequence. The same command is ignored
for 2 s after it fires (10 s for HAL); a different command works at once. `hue`
and `pong` have no voice phrase yet.

## Modes

| Mode | What you see |
|---|---|
| `music` | 40 mel-spaced spectrum bars (80–7900 Hz) along the strip; claps flash |
| `locate` | A warm spotlight on the LEDs nearest the located sound; a slow breathing glow when nothing is located. Needs the array poses and the LED path in `config/room.toml` |
| `both` | Music bars dimmed to 30 %, with the locate spotlight on top |
| `vu` | One level bar from the overall loudness; claps flash |
| `wave`, `bloom` | A wave field driven by the tonal peaks in the audio (notes, voices); noise adds nothing |
| `hal` | The HAL 9000 eye; the voice phrase or `POST /api/hal` plays the full sequence |
| `rainbow`, `chase` | Audio-independent animations |
| `markers` | Calibration pattern: LED 0, every 10th and every 50th lit in distinct colours, to count LEDs and check the strip's direction |
| `off` | Dark |
| `external` | ledroom sends nothing, so another program (e.g. the calibration) can drive the strip |

`hue` and `pong` exist in the API but are unbuilt and hidden from both panels.

## HTTP API (port 8437)

| Route | Use |
|---|---|
| `GET /api/status` | The service's live state as JSON (`State.to_dict()`: mode, audio levels, bearings, located position) |
| `GET /api/config` | Modes, array positions and facing, LED count and path |
| `POST /api/mode` | Body `{"mode": "locate"}`; 400 for an unknown mode |
| `POST /api/hal` | Play the HAL sequence (202) |
| `GET /api/events?after=ID` | Long-poll for events (e.g. the voice trigger); 204 on timeout |

Example: `curl -X POST -d '{"mode":"music"}' http://smallpi:8437/api/mode`.

## CLI (`python3 -m ledroom.cli`, or `.venv/bin/ledroom`)

| Command | Does |
|---|---|
| `run [--replay DIR]` | The service itself (systemd runs this); `--replay` plays `<array>.wav` files instead of the mics |
| `audio list` | List sound devices (the names `[[array]] device` is matched against) |
| `audio record SECONDS OUTDIR` | Record both arrays to WAV, for replay or analysis |
| `doa` | Print live bearings from each array |
| `leds markers [--host IP]` | Show the markers pattern on the strip |
| `calibrate --walls 8,1 --camera eye --markers config/markers.survey.toml --views` | Find every LED with the PS3 Eye (Gray code, several camera spots) and write `config/led_map.json`. Options: `--z-range lo,hi`, `--pitch M`, `--level 0..255`, `--out PATH` |
| `classify ...` | Train or evaluate the numpy sound classifier (not wired into the service) |

## Scripts (`scripts/`)

Each has a docstring with full usage; run with `--help`.

| Script | Use |
|---|---|
| `camera-live` | Survey markers (`--mode survey`), solve a camera's pose and so its mic array's position (`--mode pose --write`), or track a source tag for ground truth (`--mode track`). Live view at `http://smallpi:8438/` |
| `doa-trial` | Measure bearing error (`bearing --array kinect`) and position error (`position --at x,y ...`) against the running service; writes `doa_trials.csv` |
| `room-plan` | Draw the solved room: markers with uncertainty, walls, cameras, arrays (`uv run --with matplotlib scripts/room-plan plan.png`) |
| `camera-coverage` | Floor plan of where two cameras see and how well they triangulate |
| `survey-compare` | Per-marker difference between two surveys |
| `depth-noise` | Measure Kinect depth noise on a flat wall |
| `aruco-print` | Printable ArUco markers and the ChArUco board |
| `wave-live`, `wave-plot` | Visualise wave/bloom mode on the PC, live from the Pi or from scripted audio |
| `kinect-bridge`, `setup-kinect-bridge` | The Kinect camera service and its one-time setup |
| `motion-watch`, `touch-kiosk` | The motion sleeper and the wall-panel kiosk |
| `check` | Developer: run one milestone's tests, lint and stub check |

## Configuration

`config/room.toml` (copied from `config/room.example.toml`, untracked):

- `[leds]`: `mac` (found by ARP at startup, since the WLED's IP changes),
  `count`, `path` (the strip's corners in room metres, from calibration),
  `max_current_a` (default 7 A; frames are scaled to stay under it).
- `[[array]]`, one per array: `device` (matched by name), `mic_x`,
  `position` and `facing_deg` (from `camera-live --mode pose`), `gain_db`.
- `[service]`: `fps`, `api_port`, the start-up `mode`.

## Troubleshooting

- **`cannot open camera /dev/videoN`:** video numbers move between boots. The
  tools open the PS3 Eye by `/dev/v4l/by-id/...USB_Camera-B4.09.24.1...`;
  check it with `ls -l /dev/v4l/by-id/`.
- **Strip dark, service active:** check the WLED was found
  (`journalctl -u ledroom | grep leds.mac` shows a failed lookup) and that the mode is not `off` or
  `external`. motion-watch turns the lights off after 10 min of stillness.
- **Locate points at the wrong LEDs:** `room.toml` still has placeholder
  array poses or LED path; run the pose and strip calibration.
- **No reply from the WLED's web page but DDP works:** Tailscale's firewall
  drops LAN replies on this network (100.71.20.0/24 is inside its CGNAT
  range); configure WLED from another machine.
