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
