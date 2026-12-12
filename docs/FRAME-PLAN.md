# Frame plan (T1, approved by the owner 2026-12-11)

Audio-reactive room LEDs plus speaker localization from two mic arrays, for CS 437
(IoT). The CS 441 classifier (M9) is planned but lowest value: the owner may present
a different project for 441. This file is the brief for the session that *builds*
the frame (T2) and the record of why the frame is shaped this way. The build order
and status live in `frame.toml` only.

Analogue: SoupSearch (Python, pytest, measured baselines). Carries over: the
`[check]` table for pytest, `main_branch = "frame/<name>"` because the owner never
commits to the default branch. Differs: hardware in the loop, so anything judged on
the real strip/mics goes to a named checkpoint, not a test.

## Decisions (each overrulable)

| Decision | Why |
|---|---|
| The app runs on the Raspberry Pi 5 (`user@smallpi`, Debian trixie, Python 3.13), native venv + systemd, no Docker | Measured 2026-12-11: on the Pi both arrays give 4 distinct channels at 16 kHz through ALSA and sounddevice. Windows gives one mic copied to 4 channels; WSL + usbipd fails (EIO on every read). Docker adds /dev/snd and host-network setup for one process |
| Dev and tests in WSL with synthetic signals (`ledroom/sim.py`); no test needs hardware | Implementers cannot see the strip or hear the room |
| numpy only for DSP (SRP-PHAT, spectral flux, log-mel); sounddevice only in `capture.ArrayStream`, imported lazily | Few deps on the Pi; tests run without PortAudio |
| 16 kHz everywhere | Both arrays' native rate |
| DDP to WLED over UDP 4048, one packet per 300-LED frame | 900 B fits one packet; no WLED-side effects needed |
| Software current cap (7 A) in addition to WLED's ABL | 300 LEDs at full white is ~18 A on a 10 A brick |
| HTTP API + dashboard with the standard library (M7) | The IoT deliverable: remote status and control from a phone |
| Pi deployment as a milestone (M8): systemd unit + deploy script | The IoT deliverable: runs headless at boot |
| Classifier: numpy softmax regression on log-mel mean/std (M9), CPU | No GPU reservation needed; lowest value |

Verified device facts (Pi, 2026-12-11, sounddevice 0.5): input devices
`'Kinect USB Audio: - (hw:2,0)'` (4 ch, int32 native) and
`'USB Camera-B4.09.24.1: Audio (hw:3,0)'` (PS3 Eye, 4 ch, int16). ALSA card numbers
change between boots: match by name substring. Kinect level is about 20 dB below
the Eye. Mic positions: PS3 Eye mic_x = [-0.03, -0.01, 0.01, 0.03] m; Kinect
[-0.113, 0.036, 0.076, 0.113] m (unverified; clap calibration at Checkpoint B).

## Conventions (frozen; already in the stubs' doc comments)

- Room frame: 2-D floor plan, metres, angles degrees CCW from +x.
- Array frame: theta in -90..90, positive toward the +mic_x end. A source at theta
  delays mic m by `-x_m sin(theta) / c`. `facing_deg` is the broadside direction;
  +mic_x points to `facing_deg - 90`; world bearing = `facing_deg - theta`.
- Effects are pure functions returning (N, 3) uint8; no clock, no state.
- Stub marker: `raise NotImplementedError("Mx: <name>")`. Ids M1..M9, never M6b
  (the stub regex would match M6 inside M6b).

## Already written by T1 (do not redesign; fix only clear bugs, and log them)

`pyproject.toml`; `ledroom/` modules with every public signature and contract:
`config.py`, `ddp.py`, `sim.py`, `effects.markers`, `cli.py` implemented; the rest
stubs. Two stubs referenced by `cli.py` are still missing and are part of the
build: `app.run_doa_monitor(config_path) -> int`, `app.run_service(config_path,
replay=None) -> int` (M6), and `classify.cli_main(argv) -> int` (M9; `train
DATA_DIR MODEL.npz` prints held-out per-class accuracy then saves a model fitted on
all data; `predict MODEL.npz FILE.wav...` prints `<file> <label> <p>`).

## Milestones

| id | files | tier | needs | value | estimate | For |
|---|---|---|---|---|---|---|
| M0 | the frame | T1/T2 | | | | everything below can be filled without redesign |
| M1 | leds.py, effects.py (not markers) | T3 | M0 | 3 | 60k, 30 calls | the strip shows music bars, a spotlight and an idle glow without tripping the supply |
| M2 | capture.py | T2 | M0 | 1 | 100k, 45 calls | each array streams 4 separate channels into the app on the Pi |
| M3 | features.py | T3 | M0 | 4 | 70k, 35 calls | lights follow the music's bands and beats; speech is told from silence |
| M4 | doa.py | T2 | M0 | 2 | 100k, 45 calls | each array reports which way a talker is |
| A | checkpoint | T1 | M1 M2 M3 M4 | | | the frame was fillable |
| M5 | locate.py | T3 | A | 5 | 60k, 30 calls | two bearings become one room position that does not jitter |
| M6 | app.py (FileSource, App, render, run_doa_monitor, run_service) | T2 | M5 | 1 | 150k, 60 calls | the demo: music mode, locate mode, both, from live arrays or a replay |
| M7 | api.py, ledroom/static/index.html | T3 | A | 6 | 80k, 40 calls | a phone on the LAN sees levels, bearings and position live and switches mode |
| M8 | deploy/ledroom.service, scripts/deploy-pi, README "Deploy" section | T3 | M6 | 7 | 50k, 25 calls | the Pi runs the app at boot, restarts it on failure, and redeploys in one command |
| B | checkpoint, first_tryout | T1 | M6 M7 M8 | | | the owner runs it on the Pi with the real strip; clap calibration of bearing sign and channel order (owner step) |
| M9 | classify.py | T2 | M0 | 9 | 100k, 45 calls | CS 441: classify short room sounds from the same mics |

Estimates come from SoupSearch/armor_core milestones (30-line milestone 48k/27
calls; implementers ~59k before first edit).

## What the frame build (T2) must produce

1. The missing stubs above; `config/room.example.toml` (both arrays with the device
   names and dtypes above, positions on two walls, a 300-LED path, `leds.host =
   "wled.local"`); `.gitignore` (venv, caches, `/config/room.toml`, `/data/`,
   `/.claude/worktrees/`) — the owner approved this file as part of the new repo.
2. Tests, one file per milestone: `tests/test_m0_frame.py` (config parse and
   errors, DDP packets: header fields, push only on last, chunking past 480 px,
   seq bounds; markers; sim delays and bearing_from round trips) must PASS now.
   `tests/test_m1_*.py` ... `tests/test_m9_*.py` fail on their stubs. Prefer
   invariants and several cases to one golden number. Required cases:
   - M1: hsv primaries and wrap; led_positions endpoints, even spacing, multi-
     segment path, zero-length error; limit_current under-cap identity, never over
     cap, hue ratio kept, input unmodified, idle-over-cap zeros; spectrum segment
     boundaries for count not a multiple of B; spotlight peak at nearest LED and
     background far away; breathe min/max; flash 0 identity and 1.
   - M2: to_float scales and error; RingBuffer wrap, zero padding, oversize block,
     n > capacity error, total; find_device substring/case/min_channels/LookupError
     message; WAV round trip within 1 LSB, mono shape.
   - M3: rms of full-scale sine ~ -3.01 dB and silence = floor; band_levels puts a
     1 kHz tone in its band (largest by > 20 dB); Agc peak/decay/range; onsets: a
     click train on low noise fires once per click within one frame, a steady tone
     fires none after the first frames, refractory respected; NoiseFloor fall/rise;
     is_voice true for 300-3400 Hz band noise above floor, false for silence and
     for a 6 kHz tone.
   - M4: theta_grid ends; estimate_bearing on `sim.simulate_array(band_noise)` for
     both geometries at several thetas incl. negative ones and 0, plus one case at
     10 dB SNR with independent noise per mic; sharpness of a source well above
     that of independent noise. **Write a throwaway reference srp_phat in the
     scratchpad (not the repo), run the M4 tests against it, and set tolerances
     from what it achieves with margin** (Eye aperture is only 6 cm). Do the same
     for any other test whose expected value takes real maths (M5 intersection).
   - M5: world_bearing wrap and inverse of sim.bearing_from; intersect exact point
     for two arrays on perpendicular walls, None for parallel, behind, < 2 rays;
     three rays least squares; Tracker first fix, smoothing, hold then None.
   - M6: render per mode shape/dtype and off = zeros; FileSource with a fake clock
     loops; App.step with FileSources built from `sim` (one talker at a known room
     point, both arrays) gives State.position within 0.5 m after a few steps, sends
     (count, 3) uint8 under the current cap, set_mode rejects bad modes.
   - M7: server on port 0 in a thread: status JSON keys, config JSON, mode POST
     200/400, 404, GET / returns HTML.
   - M8: unit file has `ExecStart` running `ledroom run`, `Restart=on-failure`,
     `User=user`, `SupplementaryGroups=audio`, `After=network-online.target`;
     deploy script is executable and `bash -n` clean.
   - M9: mel_filterbank shape/non-negative; embed shape; train/predict on synthetic
     tone vs noise vs click clips reaches >= 0.9 held-out accuracy; save/load
     round trip gives the same probabilities.
3. `frame.toml` from the table (`[check]` for pytest + ruff, `main_branch =
   "frame/ledroom"`, test commands `uv run pytest -q --tb=short tests/test_mX_*.py`,
   M0 status done, checkpoint A and B, `first_tryout = true` on B, M8 has no stubs
   of its own so leave its stub_tag out and note it). Check the template's pytest
   regex comment: it was never run; confirm `passed` and `failed_test` match real
   `pytest -q` output.
4. `AGENTS.md`: fill every `<...>` slot (design doc = docs/DESIGN.md, milestone doc
   = docs/MILESTONES.md, no status table: delete that slot, frozen list = tests,
   public signatures and the conventions above). Delete template slots that do not
   apply rather than rewording them.
5. `docs/DESIGN.md` (conventions, data flow, decisions table from this file) and
   `docs/MILESTONES.md` (per milestone: For, files, tests, `Read:` line, notes such
   as "ArrayStream is checked by hand at Checkpoint B").
   `docs/PROJECT_LOG.md`: fill the decisions table.
6. `uv sync`, `ruff format`, then `scripts/check M1` must fail only on M1's stubs
   and missing log row; `scripts/check` with no argument must list M2, M4, M1, M3,
   M9 as ready in value order. List any test that already passes against a stub
   (it cannot tell done from not done) in your report.
7. Git: one empty commit "init" on `main`, then branch `frame/ledroom` with the
   frame commit (message per git-workflow, Co-Authored-By line from your session).
   Do not push and do not create a GitHub repo; T1 reviews first.

Report: files written, test counts per file, check output for M1 and no-arg,
tests that pass on stubs, anything in the T1 stubs you changed and why, and the
log rows you wrote.
