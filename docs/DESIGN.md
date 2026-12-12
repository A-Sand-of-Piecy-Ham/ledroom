# Design

Audio-reactive room LEDs plus speaker localization from two mic arrays, for
CS 437 (IoT). The contract for each function is its doc comment in `ledroom/`;
this page holds what spans modules and why. The brief the frame was built from
is [FRAME-PLAN.md](FRAME-PLAN.md).

## Data flow

```
mic array (Kinect, PS3 Eye)         WLED strip (300 LEDs)
   |  capture.ArrayStream               ^  ddp.DdpSender (UDP 4048)
   v                                    |  leds.limit_current (7 A cap)
RingBuffer -- block --> features  --> effects  --> app.render --> frame
                  \--> doa.estimate_bearing (per array)
                         \--> locate.world_bearing, intersect, Tracker
                                 \--> State.position --> effects.spotlight
api.py (stdlib HTTP, thread) reads State, sets mode        sim.py: test signals
```

`app.App.step` pulls one block from each array source, updates features and
bearings, tracks the position, renders a (count, 3) uint8 frame for the mode
(`music`, `locate`, `both`, `off`) and sends it. Sources are `ArrayStream`
(live) or `FileSource` (replay and tests).

## Conventions (frozen)

- Room frame: 2-D floor plan, metres, angles in degrees CCW from +x.
- Array frame: theta in -90..90, positive toward the +mic_x end. A source at
  theta delays mic m by `-x_m sin(theta) / c`. `facing_deg` is the broadside
  direction; +mic_x points to `facing_deg - 90`; world bearing is
  `facing_deg - theta`. `sim.bearing_from` returns (-180, 180].
- Effects are pure functions returning (N, 3) uint8; no clock, no state.
- Stub marker: `raise NotImplementedError("Mx: name")`. Ids M1..M9, never M6b.
- 16 kHz everywhere; numpy-only DSP; `sounddevice` imported lazily.

## Decisions

| Decision | Why |
|---|---|
| The app runs on the Raspberry Pi 5 (`user@smallpi`, Debian trixie, Python 3.13), native venv + systemd, no Docker | Measured 2026-12-11: on the Pi both arrays give 4 distinct channels at 16 kHz through ALSA and sounddevice. Windows gives one mic copied to 4 channels; WSL + usbipd fails (EIO on every read). Docker adds /dev/snd and host-network setup for one process |
| Dev and tests in WSL with synthetic signals (`ledroom/sim.py`); no test needs hardware | Implementers cannot see the strip or hear the room |
| numpy only for DSP; sounddevice only in `capture.ArrayStream`, imported lazily | Few deps on the Pi; tests run without PortAudio |
| 16 kHz everywhere | Both arrays' native rate |
| DDP to WLED over UDP 4048, one packet per 300-LED frame | 900 B fits one packet; no WLED-side effects needed |
| Software current cap (7 A) in addition to WLED's ABL | 300 LEDs at full white is about 18 A on a 10 A brick |
| HTTP API + dashboard with the standard library (M7) | The IoT deliverable: remote status and control from a phone |
| Pi deployment as a milestone (M8): systemd unit + deploy script | The IoT deliverable: runs headless at boot |
| Classifier: numpy softmax regression on log-mel mean/std (M9), CPU | No GPU reservation needed; lowest value |
| `Bearing.sharpness` = P_max / (pairs * bins), a coherence in [0, 1] (frame build, 2026-12-11) | The first definition, (max - mean) / std, measured 1.2-3.0 for a source and 1.5-2.6 for independent noise, so it could not tell them apart. Coherence is about 0.9 at 10 dB SNR, 0.58 at 0 dB, 0.33 at -5 dB, and at most about 0.06 for noise. `App.min_sharpness` default is 0.15 |

## Device facts (Pi, 2026-12-11, sounddevice 0.5)

- Input devices `'Kinect USB Audio: - (hw:2,0)'` (4 ch, int32 native) and
  `'USB Camera-B4.09.24.1: Audio (hw:3,0)'` (PS3 Eye, 4 ch, int16). ALSA card
  numbers change between boots: match by name substring.
- Kinect level is about 20 dB below the Eye (`gain_db` in the config).
- Mic positions: PS3 Eye `mic_x = [-0.03, -0.01, 0.01, 0.03]` m; Kinect
  `[-0.113, 0.036, 0.076, 0.113]` m. **unverified**: the Kinect positions come
  from memory of its teardown; clap calibration at Checkpoint B fixes them,
  along with the sign of theta and the channel order.

## Notes from building the tests

- SRP-PHAT whitens every bin it sums. A test source that fills only part of
  the band leaves the rest as whitened noise: a 300-3400 Hz source on a 300-4000
  Hz search band was 11 degrees off at +/-75 degrees on the Eye. The M4 tests use
  a source filling the whole search band. In the room, speech will not, so
  expect worse real-world accuracy than the tests show, especially on the
  Eye (6 cm aperture).
- `intersect` rightly rejects nearly parallel rays; a source close to the line
  through both arrays has no good fix. The M5/M6 tests put sources well off
  that line.
- Onset detection with an empty history can fire on the first frames; the M3
  tests skip the first 5 frames (`WARMUP`). What the detector does there is
  the implementer's choice, logged as a `gap`.
