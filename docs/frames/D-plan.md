# Frame extension D: HAL gag, voice trigger, Kinect Pong, hue mode

Drafted 2026-12-12, awaiting the owner's plan review. T1 design; a T2
session expands it into stubs, contracts, tests, `frame.toml` rows and
`docs/MILESTONES.md` entries, then T1 reviews that frame before any
milestone starts. Value order (owner): M13 HAL, M14 voice, M15 Pong, M12 hue.

Owner's words: "set up a small game using the kinect such that me and my
room mate can play pong on the lights (we pantomime hitting the light back
and forth to eachother)"; "I like localization and ground truth, but I want
model to focus on sounds prediction" (so no depth ground-truth milestone);
"tie frequency to hue"; the HAL gag: on "claude, disable lights." the PC
answers in a calm robot voice "I'm sorry Max, but I'm afraid I cannot let
you do that", lights go dark, flash red a couple of times with ominous
sounds, then a red eye pans around and blinks for a while. Swing detection:
owner chose depth (libfreenect) over camera motion.

## Decisions (each overrulable)

- New modes appended to `app.MODES`: "hue", "hal", "pong". Existing
  test `test_render_shape_and_dtype_for_every_mode` loops MODES: every new
  mode must render (N,3) uint8 from `render` or be handled by App (see HAL).
- Effects stay pure (AGENTS.md). All time/state in `app.py` or a new
  pure-state module.

### M12 hue (T3, value 4, needs M6)
- `effects.hue_wash(count, centroid_hz, level, t_since_onset, fmin=80,
  fmax=4000, ripple_speed_leds_s=150, ripple_width=12) -> (N,3) uint8`.
  Hue = 0.75 * clip(log(centroid/fmin)/log(fmax/fmin), 0, 1) (red=low,
  violet=high); value = clip(level,0,1); a ripple pair travels out from the
  centre at ripple_speed, Gaussian width ripple_width, adding value
  (capped 1) for t_since_onset < 1 s.
- `features.spectral_centroid(frame, rate) -> float` Hz (numpy, magnitude-
  weighted mean frequency; 0.0 for silence). Tests: sine at f gives ~f;
  silence 0; hue monotonic in centroid; ripple symmetric about centre.

### M13 HAL sequence (T2, value 1, needs M6, M7)
- Pure: `effects.red_eye(count, center, width=10, core=3, blink=1.0) ->
  (N,3)`: red Gaussian glow (width LEDs) plus a brighter orange-white core
  (core LEDs), all scaled by blink in [0,1]. `effects.hal_frame(count,
  t) -> (N,3)` is the whole timeline as a pure function of seconds since
  trigger: 0-1.5 dark; 1.5-4.5 three red full-strip flashes (0.5 s on,
  0.5 s off); 4.5-34.5 eye: center pans as a smooth sine over the whole
  strip (period ~8 s), blinks (blink->0 for 0.15 s) every ~3 s; after
  34.5 returns None (sequence over). Constants in one place.
- App: `App.trigger_hal()` stores trigger time and previous mode; while
  active, render uses hal_frame; when it returns None, mode restores.
  `render(mode="hal", t, ...)` with no trigger renders the eye at t (so
  the MODES loop test passes).
- API: `POST /api/hal` -> 202 {"hal": true}; GET /api/events (see M14).
- Tests: timeline phases at sample times (dark, flash on/off, eye peak
  red > green, blink dark), eye stays inside strip, restore of previous
  mode with a fake clock, the endpoint.

### M14 voice trigger + PC voice (T2, value 2, needs M13)
- Pi side `ledroom/voice.py`: `PhraseSpotter(model_dir, phrase="claude
  disable lights", rate=16000)` wrapping Vosk with a restricted grammar
  [phrase, "[unk]"]; `feed(pcm_int16) -> bool` true once per detection
  (refractory 10 s). Vosk imported at call time (like sounddevice).
  Deviation from numpy-only: speech recognition is not feasible in numpy;
  dep goes in a `voice` extra (`vosk`). Model: vosk-model-small-en-us
  (download in a script, not committed). Fed from the Eye array, channel 0,
  in App's capture loop; detection calls trigger_hal() and publishes an
  event.
- Events: `GET /api/events` long-poll (timeout 30 s) returning
  {"event": "hal", "id": n} or 204; stdlib only.
- PC side `pc/hal_voice.py` (Windows Python 3.14, stdlib + numpy if
  present, else stdlib only): long-polls the Pi over Tailscale
  (http://smallpi:8437 by default, flag to override); on "hal" plays a
  pre-rendered WAV. `pc/render_hal_audio.py` builds that WAV once: the
  line via Windows System.Speech (voice "Microsoft David Desktop", slow
  rate, SSML low pitch) through PowerShell to a temp WAV, then a slight
  pitch-down and a short reverb, followed by a synthesized drone and
  stingers timed to the red flashes (1.5-4.5 s after the light trigger;
  the Pi triggers lights when the phrase ends, the PC starts the voice at
  the same event, so lights' dark phase overlaps the speech: stretch the
  dark phase to the speech length if needed, noted as a gap). Ominous
  sounds are synthesized (numpy or stdlib math), never copied audio.
- Tests: PhraseSpotter with a fake recognizer object (no vosk in tests),
  refractory; events endpoint long-poll with a fake clock; audio renderer's
  synth parts produce the right length and no clipping (TTS part not
  tested: needs Windows).

### M15 Kinect Pong (T2, value 3, needs M6, M7)
- Depth via libfreenect (apt `freenect` + Python bindings; the T2 frame
  session checks what exists on the Pi and records the install route in
  the entry; gspca_kinect must be unbound/blacklisted for libfreenect to
  claim the camera; Kinect audio is a separate USB device and stays).
  `ledroom/kinect.py`: `DepthSource` (import at call time) yielding
  (480,640) uint16 mm frames; hardware only, never in tests.
- Pure `ledroom/pong.py`: `swing_energy(depth_prev, depth, zone_mask,
  near_mm=500, far_mm=3500) -> float` (mean |delta| of valid pixels in
  the zone); `PongState` dataclass (ball position in LEDs as float,
  velocity LEDs/s, scores, serve timer); `step(state, dt, swing_left,
  swing_right, count, zone=40) -> PongState`: ball moves; a swing while
  the ball is inside the player's end zone and moving toward them returns
  it, speed x1.08 (cap); ball past the end scores for the other side and
  re-serves after 2 s toward the scorer's opponent. `render_pong(state,
  count) -> (N,3)`: dim zone tints at both ends, a bright ball with a
  short tail, scores as dots, a miss flash on the loser's side.
  Swing threshold: per-zone adaptive (running median x k), tuning constant.
- App: mode "pong" pulls depth frames when active; render("pong") with no
  state shows a fresh serve.
- Tests: step physics (moves, returns only in zone and toward player, miss
  scores and re-serves, speed cap), swing_energy on synthetic depth,
  render shape/colours, threshold adapts.
- Checkpoint D (owner): play it.

## Premortem (three likely failures)
1. libfreenect bindings unavailable on Bookworm/arm64 -> M15 blocked: the
   frame session verifies on the Pi first; fallback recorded: build
   libfreenect's python wrapper from source, else camera-motion swing.
2. Vosk too slow or misses the phrase in a noisy room -> grammar-restricted
   small model; refractory; also expose `POST /api/hal` so the gag works by
   hand.
3. PC and Pi timing drift for voice vs lights -> both start on the same
   event; the lights' dark phase covers the speech.
