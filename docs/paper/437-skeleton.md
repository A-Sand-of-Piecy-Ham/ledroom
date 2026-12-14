# CS 437 final paper: skeleton

Facts, numbers and figures for each graded section. The prose is the
author's. The course asks that any AI-written text pasted into the paper
be marked in red, and that includes sentences copied from these bullets.

Rubric: paper 100 (Motivation 20, Technical approach 25, Implementation
25, Results 20; a Contribution section is required or the paper is not
graded); video 60 (at most 10 min, a spoken demo); overall project 40
(skill-building, innovation).

## 0. Title and one-line summary

- Working title: *ledroom: a room that hears where you are*. (Review note: "sees"
  overclaims; the cameras only calibrate, and nothing tracks people visually.)
- One line: a Raspberry Pi 5 listens through two 4-mic arrays (Kinect v1,
  PS3 Eye), works out where a sound came from, and drives a 300-LED WLED
  strip over the network, with music, locate, voice and calibration modes,
  plus a phone dashboard.

## 1. Motivation (20)

Points to make, in your words:

- Ambient light usually ignores the room. Commercial audio-reactive kits
  (LedFX, Hue Sync) react to the music's spectrum only. They don't know
  where people or sounds are, or what kind of sound it is.
- Who it's for, from the proposal: a hearing-impaired user, who sees
  where a sound came from and what kind it was (a clap, a voice, music);
  built so far: claps (flatness heuristic) and one voice trigger phrase
  ("claude disable lights", `voice.py`); the
  classifier that tells the kinds apart is not wired in (§ divergences);
  and anyone who wants the ambience to follow the room.
- Why it's IoT: sensing, edge compute on the Pi, actuation over the
  network (DDP/UDP to an ESP32 running WLED), remote control and status
  over HTTP, and headless operation under systemd.
- What makes it new: the strip's own geometry is calibrated from
  cameras (ArUco survey), so "light the LEDs nearest the sound" is a
  measured mapping, not a hand-typed one. (True of the code; the live
  `room.toml` strip path is still a placeholder until the strip
  calibration runs on the hardware: see the room-plan item in Results.)
- Citations to consider: LedFX; WLED; SRP-PHAT (DiBiase 2000;
  DiBiase, Silverman & Brandstein 2001); ArUco (Garrido-Jurado et al.
  2014); OpenCV calibration (Zhang 2000); the Kinect v1 audio array.

## 2. Technical approach (25)

- **Architecture figure (F1):** done as
  [fig-architecture.svg](fig-architecture.svg) (PNG beside it): mic arrays →
  ring buffer → features + DoA per array → bearing intersection + tracker →
  effects → current limiter → DDP → WLED, with the HTTP API serving the
  phone dashboard and the touch panel. Edit it as you like.
- **Two control surfaces, one API:** the phone dashboard (`/`) and the
  3.5" wall panel (`/touch`, Chromium kiosk on the Pi's SPI screen) are
  both clients of the same stdlib HTTP API (`/api/mode`, `/api/hal`,
  `/api/status`). Local and remote control without any server-side
  difference is a clean IoT point.
- **Audio features:** FFT bands, onset detection, spectral flatness (the
  clap detector).
  - Music bars: 40 mel-spaced bands from 80 to 7900 Hz, drawn with linear
    interpolation between band centers and a continuous hue, so the strip
    reads as one frequency axis instead of 7 blocks.
  - Each bar scales to its own recent peak (12 dB range; drawn brightness
    = level², `gate_range_db`, `music_gamma` in `config.py`) above a tracked
    noise floor, but its full scale may sit at most 12 dB below the loudest
    bar's. Without that cap an overtone 30 dB under its note lit at full
    brightness (pure-sine test: 1.00), so every note also lit the octaves
    above it; with it the overtone reads 0.4 at the test's 30 dB range
    [tests/test_band_cap.py], and is dark at the live 12 dB range.
  - Range and gamma, tested on a recording (Musopen, *In the Hall of the
    Mountain King*, public domain, 100–130 s rendered offline through the
    same pipeline): at 30 dB and linear brightness 79% of LEDs sat above
    half at all times, a near-static rainbow; at 12 dB and level² 18% do,
    and single notes and the rhythm show as separate blobs. Mean lit 0.68
    → 0.23. unverified: through the speaker, room and mic. Figures
    [fig-music-before.png](fig-music-before.png) (30 dB, linear) and
    [fig-music-after.png](fig-music-after.png) (12 dB, level²), each the
    input band levels beside the strip over time, from
    `uv run --with matplotlib --with soundfile python docs/paper/render_music.py
    IN.wav OUT.png 100 30 [range_db=30 gamma=1]` on a 16 kHz mono WAV.
  - Clap = onset (spectral flux > 3× its running median) whose block has
    flatness ≥ 0.45. An idle room on the Pi peaks at 0.32–0.37, which sat
    above the first cutoff (0.35) and flashed on every beat. unverified: a
    real clap's flatness.
- **Direction of arrival:** SRP-PHAT over mic pairs, searched over
  theta from −90 to 90°, in a 300–4000 Hz band. The confidence is
  `sharpness = P_max / (pairs × bins)`, a coherence in [0, 1]:
  - about 0.9 at 10 dB SNR, 0.58 at 0 dB, 0.33 at −5 dB;
  - at most about 0.06 for noise;
  - gate at 0.15.
  - The first definition, (max − mean)/std, could not tell a source
    from noise (1.2–3.0 vs 1.5–2.6). That's a good "what went wrong"
    item.
- **Localization:** each array's bearing is turned into a world
  bearing (`facing_deg − theta`), two rays are intersected (nearly
  parallel rays are rejected), and a tracker smooths the result.
- **Room and camera calibration (F2, F3):**
  - ChArUco lens calibration per camera.
  - A bundle-adjusted ArUco marker survey with Kinect depth priors, soft
    wall/corner priors and chi² outlier gating.
  - 5-fold cross-validation and a bootstrap over camera positions.
  - Walls are fitted as lines, so the room may be off-square.
  - LED positions come from a camera scan (`config/led_map.png`).
  - Strip calibration, three versions:
    1. M11: one fixed camera, one LED lit at a time (~40 s), 2-D map only.
    2. M17: the strip is modeled as a polyline along two surveyed walls
       (corner index, height, LED pitch) and fitted by reprojection
       error from one ArUco-posed view; it fails when the whole strip
       doesn't fit in that view.
    3. M18: handheld, many views. Every LED blinks its index as a 9-bit
       Gray code (pattern + inverse per bit, ~2 s per view), decoded per
       pixel because neighboring LEDs are ~3 px apart and their blobs
       merge. Each view has its own ArUco pose; a view is rejected if the
       dark frames before and after differ (the hand moved). All views
       are pooled into one fit. Considered and not built: a single-shot
       color De Bruijn code (tolerates motion, but color classification
       on the PS3 Eye and occlusion breaking code windows made it ~2–3×
       the work).
- **Effects:** pure functions that return an (N, 3) frame. A software
  7 A current cap runs on top of WLED's ABL, because 300 LEDs at full
  white draw about 18 A on a 10 A supply.
- **Voice / HAL:** a Vosk phrase spotter on the Pi triggers a scripted
  HAL 9000 sequence (M13/M14).

## 3. Implementation details (25)

| Part | Choice | Why |
|---|---|---|
| Compute | Raspberry Pi 5, Debian trixie, Python 3.13, venv + systemd | Measured: only the Pi gives 4 distinct channels per array (Windows: 1 mic copied ×4; WSL+usbipd: EIO) |
| Mics | Kinect v1 (4 ch, int32; mic_x −0.113, 0.036, 0.076, 0.113 m) and PS3 Eye (4 ch, int16; 6 cm aperture) | Cheap 4-mic arrays with USB audio |
| Audio I/O | ALSA via sounddevice, 16 kHz, devices matched by name (card numbers move between boots) | Native rate of both arrays |
| DSP | numpy only | Few dependencies on the Pi; tests run without hardware |
| LED link | DDP over UDP 4048, one 900-byte packet per 300-LED frame, to WLED on an ESP32 (Gledopto) | One packet per frame; no WLED-side effects |
| Finding the controller | `leds.mac` in room.toml; at startup the Pi reads its ARP (neighbor) table for that MAC, and if it is missing sends one UDP packet to every address in the /24 so the kernel ARPs each, then reads the table again (`ledroom/netfind.py`) | The room network is DHCP with no reservation, so the WLED's IP changes when it rejoins; its MAC does not |
| Control | stdlib HTTP API + phone dashboard | Remote status and mode control |
| Wall panel | Inland 3.5" SPI touchscreen (ILI9486 + XPT2046), kernel DRM `ili9486` driver via the `piscreen` overlay, Chromium kiosk from labwc autostart | Local control without a phone; no vendor driver scripts |
| Vision | OpenCV ArUco/ChArUco; libfreenect Kinect bridge (shared memory) | Calibration and depth |
| Voice | Vosk small-en model | Offline, runs on the Pi |
| Tests | 499 tests (`pytest --collect-only`, 2026-12-13) on synthetic signals (`ledroom/sim.py`), `scripts/check` per milestone | No test needs the hardware |

Tools built for the project (full list and usage in `docs/USER_GUIDE.md`;
cite it in the paper as the repo's user guide):

| Tool | What it does | Why it belongs in the writeup |
|---|---|---|
| `ledroom run` (systemd service) | Capture → SRP-PHAT + features → effects → current cap → DDP, 40 fps; HTTP API on 8437 | The system itself |
| Phone dashboard (`/`) and wall panel (`/touch`) | Mode control and live status over the HTTP API | The IoT control surface |
| `scripts/camera-live` | ArUco survey (bundle-adjusted, Kinect depth priors), camera pose → mic-array position, source-tag tracking for ground truth | How the room is measured without a tape |
| `ledroom calibrate --walls --views` | Handheld Gray-code strip mapping from several views (M18) | How each LED's room position is found |
| `scripts/doa-trial` | Bearing and position error against the live service | Produces the Results numbers |
| `ledroom/netfind.py` | Finds the WLED by MAC through ARP | The networking story (DHCP, ARP, CGNAT) |
| `scripts/kinect-bridge` | One process owns the Kinect camera; colour via v4l2loopback, depth via shared memory | Lets the survey, motion-watch and calibration share one camera |
| `scripts/motion-watch` | Sleeps the lights after 10 min still; wakes or plays HAL on motion | Second sensor-driven behaviour |
| `scripts/room-plan` | Floor plan of the solved room with uncertainty ellipses | Figure for Results |
| `scripts/check` + 499 tests | Per-milestone test, lint and stub check on synthetic signals | How agent-written code was verified |

- Networking (course material: ARP, DHCP, the link layer below IP): we
  could not set a DHCP reservation, so the WLED moved (.252, then .4).
  We find it by MAC through ARP rather than by IP. ARP runs at the link
  layer, below the Pi's iptables firewall, and that mattered: the room LAN
  (100.71.20.0/24) sits inside Tailscale's CGNAT range 100.64.0.0/10, so
  Tailscale's `ts-input` chain dropped every IP reply from the LAN (HTTP
  and ping to the WLED both failed), while ARP replies and our outbound
  DDP were unaffected. Tested: with the ARP table flushed and a wrong
  `host` in the config, the lookup found the controller at .4.
- Build process (counts as skill-building): a strong model wrote the
  frame (contracts, stubs, tests); weaker models filled in milestones
  M1–M14 against those checks; you reviewed at checkpoints.
- Citations list: LedFX, WLED, DDP spec, OpenCV, libfreenect, Vosk,
  sounddevice/PortAudio, numpy, SRP-PHAT papers, ArUco paper.

### Divergences from the proposal

| Proposal | Built | Reason (one line each, yours) |
|---|---|---|
| LedFX for music effects | Own Python → DDP stack | LedFX can't take per-LED position input from our model |
| Pi Pico / Pi 4 | Pi 5 | 4-channel capture of both arrays |
| Pretrained model picks mode (music/clap/idle/voice) | Modes from the dashboard; clap from spectral flatness; voice via Vosk; numpy classifier exists but isn't wired into the app | Time went into localization |
| Camera LED calibration (optional) | Built: ArUco room survey + LED map | Became the base for localization |
| Sound localization (stretch) | Built: SRP-PHAT on two arrays + intersection | Core feature now |
| — | HAL voice sequence, phone dashboard, systemd service | Added |
| — | Touchscreen wall panel for picking modes and games | Added |
| — | Handheld Gray-code strip calibration (M18) | One fixed view couldn't see the whole strip |
| Hue mode, Kinect Pong (extension D) | Not built (stubs) | Time; hidden or listed as future work |

## 4. Results (20)

Measured (the source of each number is in brackets):

- Real-time budget on the Pi 5 [live `/api/status`, 5 samples over 10 s;
  `App.step` timed over 200 frames per mode with simulated talker audio,
  2026-12-13, before the 12 dB / gamma change, which adds one numpy power
  per frame; re-run on the Pi to be exact]:
  - the service holds 40.0 fps (target 40, i.e. 25 ms per frame);
  - compute per frame, median / p95 / max in ms: music 4.8 / 14.6 / 17.9,
    locate 3.5 / 7.3 / 9.3, both 4.5 / 10.2 / 12.3, wave 3.4 / 8.8 / 13.8;
    every frame fits the 25 ms budget;
  - CPU: ledroom 16% of one core, the Kinect bridge 30%; load average 0.5
    on 4 cores.
  - Latency from sound to frame, estimated, not measured: the onset is
    seen in the first 64 ms analysis block (1024 samples) after it, then
    up to one 25 ms frame plus about 5 ms of compute. WLED's own delay is
    unknown; the 60 fps video test settles the total.

- Lens calibration RMS reprojection: Kinect 0.25 px, PS3 Eye 0.32 px;
  HFOV 64.3° / 63.3° [`config/cameras/*.json` on the Pi].
- Kinect depth noise at a flat wall [`config/depth_noise.csv`; figure
  [fig-depth-noise.png](fig-depth-noise.png), from
  `uv run --with matplotlib docs/paper/fig_depth_noise.py`]:
  - at ~1.1 m: temporal σ 0.4–0.9 mm, spatial RMS about a plane 4.3–5.5 mm;
  - at ~2.3 m: temporal σ 3.3–8.7 mm, spatial RMS 11.8–12.2 mm;
  - so the assumed 10 + 3d² mm model is conservative by about 2–3×.
  - Two 2 m rows have a spatial RMS of 422 mm: treat them as a bad plane
    fit and drop them or explain them.
- Depth-to-color registration shift: about −8 px in x, +3 px in y.
  Only the rows with correlation peak ≥ 0.15 count.
- Room survey [`python3 -m ledroom.survey resolve --cv 5` on the Pi,
  2026-12-13; 81 keyframes, 14 markers solved]:
  - reprojection RMS 0.51 px over all corners; depth RMS 2.1 cm;
  - 5-fold cross-validation: held-out reprojection 0.54 px and held-out
    depth 25 mm over 756 corners; marker positions move 1.5 cm RMS
    between folds (worst 2.4 cm);
  - room size H 2.689 m ± 3.9 cm, MAX_X 3.835 m ± 8.6 cm, MAX_Y 4.476 m
    ± 1.6 cm;
  - fitted corner angles 88.7 / 91.6 / 91.2 / 88.5° (the room isn't
    square);
  - the solve also fits the Kinect's depth bias (corrected = 0.9695 ×
    measured + 7.8 mm) and a depth σ of 2.5 + 3.39 d² mm, an upper bound
    since it includes solver error (the dotted curve in the depth-noise
    figure);
  - unresolved conflicts to report honestly: id 15 (y +5.5 cm), id 3
    (z +4.5 cm), id 2 (y −3.2 cm), id 19 never seen. The report marks
    every marker "needs more views" (σ over 2 cm or view spread under
    20°). Say both: the cross-validated 1.5 cm is what the solve achieved;
    the flag is the survey's own strict threshold for re-filming.
- Room plan figure: `python3 scripts/room-plan plan.png` on the Pi draws
  the solved markers, walls, arrays and LED path. **Not usable yet:** the
  array positions and LED path in `config/room.toml` are still the
  placeholders (a 5 × 4 m room), so the strip is drawn outside the walls.
- DoA synthetic results: the coherence values in section 2; an
  11° error at ±75° on the Eye for a narrow-band source (the PHAT
  whitening lesson).

Still to measure (each about 10 min; pick 1–2). First, two prerequisites:

- Restart done 2026-12-13.
- Array poses and the strip path, from the cameras (no tape): both
  arrays sit inside cameras, so `scripts/camera-live --camera ps3eye
  --mode pose --write` (and `--camera kinect`) solves each camera's pose
  from the surveyed markers and prints the array's `position` and
  `facing_deg` for `config/room.toml`; the strip path comes from
  `ledroom calibrate --walls 8,1 --camera eye --markers
  config/markers.survey.toml --views`. As of 2026-12-13 the Pi has no
  `*_pose.json` and `room.toml` still holds the example path. Without
  them the position trial and locate mode
  point at the wrong LEDs; the bearing trial is relative to the array,
  so it works without them.

- **DoA on hardware:** clap at 5 known bearings (−60, −30, 0, 30, 60°)
  per array, 5 claps each, and report the mean absolute error and
  sharpness. From the PC or the Pi, with the service running:
  `scripts/doa-trial bearing --array kinect`, then `--array eye`. It
  prompts for each angle (counter-clockwise from the array's facing
  direction), listens 6 s, and prints the table; raw samples go to
  `doa_trials.csv`.
- **Localization:** stand at 3 known spots and report the position-fix
  error in cm: `scripts/doa-trial position --at 1.0,1.5 --at 2.0,2.5
  --at 3.0,1.0` (room metres as in room.toml).
- **Latency:** clap to LED change, filmed at 60 fps (frames ÷ 60).

What went wrong / lessons (pick what you want to say):

- Windows/WSL couldn't capture multichannel audio, so the system moved
  to the Pi.
- The first confidence measure couldn't separate noise from a source.
- A Tailscale CGNAT rule dropped LAN replies, so WLED is configured from
  the PC.
- ArUco marker conflicts: needing to re-film some markers; the tape-ruler
  limits.
- Voice was built but not wired into the default run until late.

## 5. Contribution

Solo (Max Wanger). Say which parts are your own and which are open
source (WLED firmware, OpenCV, Vosk, libfreenect), and how AI coding
agents were used (they wrote code against tests you specified and
reviewed). The course asks for openness about original contribution.

## Video (≤ 10 min, spoken, 60 pts): shot list

1. 0:00–0:45: the room, the hung strip, the two arrays and the Pi.
   One sentence on what it does.
2. 0:45–2:00: architecture figure F1, talked through.
3. 2:00–4:00: **music mode** with a song playing, then **clap**, showing
   the flash.
4. 4:00–5:30: **locate mode**: walk the room clapping or talking; the
   lit segment follows. Show the phone dashboard's bearing and position
   at the same time.
5. 5:30–6:30: the phone dashboard and the wall panel: tap a mode on the
   touchscreen, show the strip change and the phone follow.
6. 6:30–7:30: voice trigger → HAL sequence (if wired by then).
7. 7:30–8:45: calibration: a marker photo, the survey output, the LED
   map image, and the measured numbers on one slide.
8. 8:45–9:45: what went wrong and the lessons; close.

Record the demo segments first. They need the room and they fail in
interesting ways.
