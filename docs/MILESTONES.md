# Milestones

Build order, tiers and dependencies are in `frame.toml`; this page says what
each milestone asks for. Contracts are the doc comments in `ledroom/`. All
tests run on synthetic signals from `ledroom/sim.py`; none needs hardware.

A milestone is done when `scripts/check Mx` passes **and** every file it names
is written, tested or not.

## M1: LED strip

- **For:** the strip shows music bars, a spotlight and an idle glow without tripping the supply.
- **Files:** `ledroom/leds.py`; `ledroom/effects.py` (everything except `markers`, which is written).
- **Tests:** `tests/test_m1_strip.py`.
- **Read:** DESIGN.md "Conventions".
- **Notes:** `limit_current` must never exceed the cap and must keep the hue ratio.

## M2: Audio capture

- **For:** each array streams 4 separate channels into the app on the Pi.
- **Files:** `ledroom/capture.py`.
- **Tests:** `tests/test_m2_capture.py`.
- **Read:** DESIGN.md "Device facts".
- **Notes:** `ArrayStream`, `list_devices` and `record` open sound hardware, so no test calls them; Checkpoint B checks them by hand on the Pi. Import `sounddevice` inside them only.

## M3: Audio features

- **For:** lights follow the music's bands and beats; speech is told from silence.
- **Files:** `ledroom/features.py`.
- **Tests:** `tests/test_m3_features.py`.
- **Notes:** the tests skip the first 5 frames of onset detection; choose what happens there and log a `gap`.

## M4: Direction of arrival

- **For:** each array reports which way a talker is.
- **Files:** `ledroom/doa.py`.
- **Tests:** `tests/test_m4_doa.py`.
- **Read:** DESIGN.md "Conventions", the `sharpness` decision, and "Notes from building the tests".
- **Notes:** tolerances were set from a throwaway reference SRP-PHAT with margin (2 degrees clean, 4 degrees at 10 dB SNR). If a correct implementation misses one on the Eye, that is a `dispute`.

## Checkpoint A

T1 review: did the frame hold up? Reads the log rows and `session-cost --agents`.

## M5: Locate

- **For:** two bearings become one room position that does not jitter.
- **Files:** `ledroom/locate.py`.
- **Tests:** `tests/test_m5_locate.py`.
- **Read:** DESIGN.md "Conventions".

## M6: App

- **For:** the demo: music mode, locate mode, both, from live arrays or a replay.
- **Files:** `ledroom/app.py` (`FileSource`, `App`, `render`, `run_doa_monitor`, `run_service`).
- **Tests:** `tests/test_m6_app.py`.
- **Read:** DESIGN.md "Data flow".
- **Notes:** `run_doa_monitor` and `run_service` open hardware; checked by hand at Checkpoint B, but their stubs must still be replaced. `cli.py` already calls them.

## M7: HTTP API and dashboard

- **For:** a phone on the LAN sees levels, bearings and position live and switches mode.
- **Files:** `ledroom/api.py`; new file `ledroom/static/index.html`.
- **Tests:** `tests/test_m7_api.py`.
- **Notes:** standard library only. The page is not tested beyond `GET /` returning HTML; it is part of the work.

## M8: Pi deployment

- **For:** the Pi runs the app at boot, restarts it on failure, and redeploys in one command.
- **Files (all new):** `deploy/ledroom.service`, `scripts/deploy-pi` (executable), and a `README.md` with a "Deploy" heading.
- **Tests:** `tests/test_m8_deploy.py`.
- **Notes:** no stubs of its own. The unit runs `ledroom run` as `User=user` with `SupplementaryGroups=audio`. Target is `user@smallpi`. Nothing here is run against the Pi until Checkpoint B.

## Checkpoint B

First tryout. The owner runs the app on the Pi with the real strip, and does the clap calibration of bearing sign, channel order and the Kinect `mic_x`. Also checks `ArrayStream`, `run_doa_monitor` and `run_service` by hand.

## M9: CS 441 classifier

- **For:** classify short room sounds from the same mics.
- **Files:** `ledroom/classify.py` (including `cli_main`).
- **Tests:** `tests/test_m9_classify.py`.
- **Notes:** lowest value; the owner may present another project for 441. `cli_main(argv)`: `train DATA_DIR MODEL.npz` holds out 20% per class (seeded), prints held-out per-class accuracy, then fits on all data and saves; `predict MODEL.npz FILE.wav...` prints `<file> <label> <p>`; returns 2 for bad usage.

## M10: Test effects

- **For:** the owner can check the hung strip (every LED lights, direction, power) and see something react to sound before the mics are placed.
- **Files:** `ledroom/effects.py` (`rainbow`, `chase`, `vu`), `ledroom/app.py` (`render`: the three test modes).
- **Tests:** `tests/test_m10_effects.py`; M6 and M7 suites run too, because they loop over `MODES`, which now holds the test modes.

## M11: Camera calibration

- **For:** the spotlight lands where the talker is, even though the strip was hung by hand with slack at the corners.
- **Files:** `ledroom/calib.py`, `ledroom/app.py` (`App._load_led_xy`).
- **Tests:** `tests/test_m11_calib.py`.
- **Notes:** `run_calibration` is hardware (PS3 Eye at `/dev/video9`, the strip): no test calls it. Import `cv2` inside it only (the `calib` extra). Set the camera with `v4l2-ctl` through `subprocess`; the PS3 Eye's controls are `auto_exposure` (1 = manual), `exposure` 0..255, `gain_automatic`, `gain` 0..63, `white_balance_automatic`. Look up the OpenCV capture API you use (implementer-web).

## Checkpoint C

The owner hangs the strip, runs `chase` and `rainbow` (every LED, direction, no brownout at the power cap), then `ledroom calibrate` with the PS3 Eye, and checks the written PNG.

# Extension D: hue, HAL, voice trigger, Pong

Added 2026-12-12 from T1's plan (`docs/frames/D-plan.md`, in the main checkout). The frame put `App` seams in place so that M12, M13, M14 and M15 each edit only their own methods and files. The new modes `hue`, `hal` and `pong` render black until their milestone replaces the `_unbuilt` placeholder in `app.render`, so the M6 and M7 loops over `MODES` keep passing.

## M12: Hue mode

- **For:** a room sound changes the colour of the whole strip by its pitch, so the owner sees low voices red and high sounds violet.
- **Files:** `ledroom/features.py` (`spectral_centroid`), `ledroom/effects.py` (`hue_wash`), `ledroom/app.py` (`App._hue_inputs`, the `hue` branch of `render`).
- **Tests:** `tests/test_m12_hue.py`; M6, M7 and M10 suites run too (they loop over `MODES`).
- **Notes:** the contract is the `hue_wash` docstring. `_hue_inputs(block, t)` returns `{"centroid_hz": ..., "t_since_onset": ...}`; `render("hue", ...)` uses the mean of `levels` as `level`.
- **If-then:** if a test needs a colour, compare hue through `colorsys`, not exact RGB: brightness scaling rounds.

## M13: HAL sequence

- **For:** the owner (or a guest) triggers the 34.5 s HAL scene: dark, three red flashes, then a sweeping red eye, and the strip goes back to its mode.
- **Files:** `ledroom/effects.py` (`red_eye`, `hal_eye`, `hal_frame`), `ledroom/app.py` (`App.trigger_hal`, `App._hal_tick`, the `hal` branch of `render`), `ledroom/api.py` (`POST /api/hal`).
- **Tests:** `tests/test_m13_hal.py`; M6 and M7 suites run too.
- **Notes:** the timeline constants `effects.HAL_*` are given and frozen. The PC audio is laid against them, so a change to `HAL_DARK_S` changes `pc/render_hal_audio.py` too (M14 tests the equality). `trigger_hal` publishes `"hal"` to `events` when one is wired (duck-typed: `publish(name)`).
- **If-then:** if Vosk misses or is not installed, `POST /api/hal` (and the dashboard or `curl`) triggers HAL by hand; that path must work without M14. If the PC voice and the Pi lights drift, both start on the same event: do not add a second clock.

## M14: Voice trigger

- **For:** saying "Claude, disable lights" near the Kinect mics starts HAL on the strip and the voice track on the PC at once.
- **Files:** `ledroom/voice.py` (`PhraseSpotter`, `EventLog`), `ledroom/api.py` (`GET /api/events`), `ledroom/app.py` (`App._feed_voice`), `pc/hal_voice.py`, `pc/render_hal_audio.py`.
- **Tests:** `tests/test_m14_voice.py`; M7 and M13 suites run too.
- **Notes:** needs the `voice` extra only at Checkpoint D; tests use a fake recognizer, so `vosk` is never imported. Whether `vosk-model-small-en-us-0.15` honours a phrase grammar is unverified (Vosk's grammar needs a dynamic-graph model): if the small model ignores it, match the phrase in the free-text result instead, which `PhraseSpotter` already does. The `pc/` stubs are NOT covered by the stub check (it scans `ledroom/` only).
- **If-then:** before PASS, `grep -rn 'NotImplementedError("M14' pc/ ledroom/` must print nothing. If a test needs the real clock or network, use `EventLog(clock, sleep)` with fakes and `127.0.0.1` only. If the HAL line (about 3 s) is longer than the dark phase, raise `effects.HAL_DARK_S` and `FLASH_START_S` together and log a `subtask`.

## M15: Kinect Pong

- **For:** two people swing their arms in front of the Kinect and play Pong along the LED strip.
- **Files:** `ledroom/pong.py`, `ledroom/kinect.py` (`DepthSource`), `ledroom/app.py` (`App._pong_tick`, `App.close`, the `pong` branch of `render`).
- **Tests:** `tests/test_m15_pong.py`; M6 and M7 suites run too.
- **Notes:** Pi route probed 2026-12-12 over `ssh user@smallpi` (Debian 13 trixie, aarch64, Python 3.13.5), nothing installed. apt has `libfreenect0.5t64`, `libfreenect-dev` and `libfreenect-bin`; it has no `python3-freenect`, and the PyPI `freenect` 0.1.0 is a third-party sdist wrapper. So `DepthSource` calls `libfreenect_sync` (`freenect_sync_get_depth`) through `ctypes`; `libfreenect-dev` ships the library and `libfreenect_sync.h`. The depth-format enum value (5, `FREENECT_DEPTH_MM`) is from memory: check it against the installed header. The kernel module `gspca_kinect` is loaded and must be blacklisted. Only `DepthSource` touches the Kinect; `App` takes a `depth_factory` and runs Pong with no swings when it raises `OSError`.
- **If-then:** if libfreenect cannot be installed or built, fall back to a motion-from-camera swing (the PS3 Eye) behind the same `read() -> (480, 640) uint16` shape, and log a `subtask`. If a test needs a depth frame, build it with `np.full`; never open a device.

## Checkpoint D

The owner installs `libfreenect-dev` and the `voice` extra on the Pi, plays Pong with two swingers, says the phrase, and plays the PC track against the strip. Also checks `DepthSource`, the real Vosk recognizer and the `pc/` scripts by hand, and judges whether the 1.5 s dark phase is long enough for the spoken line.

# Extension E: wall panel

## M16: Touchscreen wall panel

- **For:** anyone in the room picks a light mode or a game (Pong, HAL) by tapping the 3.5" screen on the Pi, without a phone. It is a second client of the M7 API, so the paper can show one networked device with a local panel and a remote dashboard.
- **Files:** `ledroom/static/touch.html`, `ledroom/api.py` (`GET /touch`), `scripts/touch-kiosk`.
- **Tests:** `tests/test_m7_api.py` (`test_touch_serves_the_wall_panel_html`).
- **Notes:** the screen is an Inland 3.5" SPI hat (ILI9486 display, XPT2046/ADS7846 resistive touch, 480x320). The Pi's `piscreen` overlay binds `waveshare,rpi-lcd-35`, the in-kernel DRM `ili9486` driver (checked on the Pi, kernel 6.18), so it is a normal DRM output that labwc drives; no LCD-show scripts. Setup: `dtoverlay=piscreen,speed=16000000,rotate=90` in `/boot/firmware/config.txt`, reboot, then `~/ledroom/scripts/touch-kiosk &` in `~/.config/labwc/autostart`. Unverified on hardware: the overlay values, the output name labwc gives the panel, and whether touch lines up with the picture after rotation (if not, the overlay's `swapxy`/`invx`/`invy` parameters or a labwc `<touch mapToOutput=...>` entry fix it).
- **If-then:** if the hat cannot sit on the header beside the PiCar-X Robot HAT (the `hifiberry-dac` overlay is its speaker), wire the hat's SPI pins with jumpers or drop the HAL speaker, and log which.
