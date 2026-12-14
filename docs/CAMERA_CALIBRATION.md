# Camera calibration from ArUco markers

The cameras (Kinect RGB, PS3 Eye) find their own position and heading in the room from
printed markers. Then `scripts/camera-coverage` shows which placements localise well.
Code: `ledroom/camcal.py`. Needs OpenCV: `uv sync --extra camera`, or on the Pi the system
`python3` (cv2 4.10).

Room frame: metres, x/y on the floor, z up, angles degrees counter-clockwise from +x.

## Owner workflow with surveyed markers (start here)

Use this when the marker positions are not tape-measured. The room's constraints are in
`config/survey.example.toml` (ids 0, 5, 1 on the y = 0 wall, 2 and 4 on the y = MAX_Y wall, 3
and 7 on the floor, 17 and 19 on the ceiling, 18 on the low-x wall; id 1 at x = 0.11, id 0 and 2
at x = MAX_X - 0.11, id 0 at z = 2.02). MAX_X, MAX_Y, the ceiling height H and the wall x = X0
are solved. Code: `ledroom/survey.py`, tool: `scripts/camera-live`.

1. **Print and stick up.** Section 1 below. Marker side 150 mm (measured). Source tags 20-25
   are about 100 mm; if you measure them, set `source_size_m` in `config/survey.toml`.
2. **Copy the constraints.** `cp config/survey.example.toml config/survey.toml`; fix anything
   that differs from the room (the file is gitignored).
3. **Lens calibration, once per camera** (section 3): `camcal intrinsics` for `kinect` and for
   `eye`. Without it camera-live guesses a field of view and every position is rough.
4. **Survey with the Kinect (it has depth).** Depth comes from the `kinect-bridge` service
   (section "Kinect bridge" below), running since 2026-12-12; nothing to stop or switch, and
   `motion-watch` keeps running. Then
   `scripts/camera-live --camera kinect --mode survey --write` and open `http://smallpi:8438/`.
   Walk the camera slowly along each wall, the floor and the ceiling markers, so that every view
   shows two or more markers and neighbouring views share a marker. Each view must show a wall
   marker (floor and ceiling markers alone cannot fix the orientation and are dropped). It
   prints the solution every 3 keyframes: stop when every sigma is a few cm and no id is flagged
   UNDETERMINED. Ctrl-C solves once more and writes `config/markers.survey.toml`. Without the
   bridge, the same command runs RGB-only (the first line it prints says which source it
   found): it still solves, with looser sigma.
5. **Survey with the PS3 Eye.** `scripts/camera-live --camera ps3eye --mode survey --write`.
   It adds its frames to `config/survey_frames.json` (the Kinect's are kept), so the solution
   uses both cameras. Aim for views that connect marker groups the Kinect saw apart.

   **Spec check.** After each solve the survey also asks whether something you gave in
   `config/survey.toml` looks impossible, so that you fix the file and do not trust a bent
   solution. A `SPEC CONFLICTS` block tops the report (and the overlay and `/state.json`;
   `spec check: no conflicts` otherwise). It lists, with marker id, what you gave, what the
   data say and the difference: a given or shared coordinate whose free fit differs by over
   3 sigma and 3 cm (found by releasing the most suspect ones and solving again, so the final
   solve and `ledroom.survey resolve` check six, a periodic solve two); a wall yaw that another
   right-angle yaw fits much better (rms down by a quarter); a floor or ceiling marker whose
   normal is over 15 deg off vertical; MAX_X, MAX_Y or H under 1 m, a marker outside the room's
   height or two closer than their size; a marker never seen (final solve only); a marker with
   over half its observations gated out. A wrong given value bends its neighbours, so the
   list can include a marker next to the real culprit: fix the largest conflict first, solve
   again. Code: `survey.check_spec`.
6. **Check and install.** `uv run --with matplotlib scripts/room-plan plan.png` draws markers
   with uncertainty ellipses, the walls, both cameras and the mic arrays. Look at it, then
   `cp config/markers.survey.toml config/markers.toml`.
7. **Pose, after each camera move.** `scripts/camera-live --camera ps3eye --mode pose --write`
   (and `--camera kinect`). It prints the `position` and `facing_deg` for the `[[array]]` in
   `config/room.toml` and writes `config/cameras/<name>_pose.json`; copy the two lines into
   room.toml by hand.
8. **Track, for ground truth.** Put a source tag (ids 20-25) on the speaker, start the
   service, then `scripts/camera-live --camera ps3eye --mode track --log run.csv`. Each row is
   the tag's room position and the service's bearing per array, so the DOA error can be
   computed against the camera's position. Needs a fresh pose for that camera (step 7).
9. **Driver switching.** None any more: the bridge owns the Kinect camera (section "Kinect
   bridge" below). The PS3 Eye needs nothing.

**Send back:** `config/markers.survey.toml`, `config/survey_frames.json`, the text of the last
survey report (rms px, shared values with sigma, any UNDETERMINED line), `plan.png`,
`config/cameras/*.json`, the track CSV, and a note of whether depth was on (the overlay says
`depth: on`).

What the numbers mean: `rms` is the mean pixel error of the fit (about 0.3-0.5 px is
healthy); sigma is the 1-sigma uncertainty in cm from the fit's covariance (huge = nothing in
the data fixes that value); `UNDETERMINED` lists ids or shared values over 0.5 m. Unverified
on hardware: the Kinect depth path (ctypes enums), and the survey on real frames; it is tested
on rendered and synthetic views only (`tests/test_survey.py`).

## Data to collect for the paper (no tape measure needed)

Only a ~30 cm ruler is assumed. Do these in order; each gives one number or table for the
accuracy section. Everything is appended to files under `config/` (gitignored) except where
noted.

0. **Marker physical state.** Print at 100 percent scale (no "fit to page"; printers scale
   1-3 percent, and the whole survey scales with the marker size). Measure the black square's
   side of each marker with the ruler to 1 mm. Put the mean as the top-level `size_m` in
   `config/survey.toml`, and a marker's own reading in its `[[marker]]` as `size_m = 0.148`
   (survey, pose and track all use it; the written `markers.survey.toml` carries it). Stick
   markers flat: curled paper biases the corners, so tape
   all four corners. Let the Kinect run at least 10 minutes before depth work: depth is
   reported to drift while it warms up (unverified: not measured here).
1. **Lens calibration** (section 3), one per camera. Number: its RMS reprojection error in px
   (in `config/cameras/<name>.json`, `rms_px`) and the horizontal field of view.
2. **Depth noise at 1, 2 and 3 m.** Aim the Kinect square at a flat wall at each distance
   (distance does not need measuring; the tool reads it from the depth). At each:
   `scripts/depth-noise --frames 100 --label wall-1m --plot noise.png`. Numbers: temporal
   sigma (mm), spatial residual about a plane (mm), the survey's assumed sigma, valid
   fraction, one row each in `config/depth_noise.csv`. The PNG compares the measured points
   with the assumed `10 + 3 d^2` mm curve. For the registration offset, run it once with a
   box or door frame in view: it prints the shift (dx, dy) in px between colour edges and
   depth edges and a correlation peak; below 0.15 the scene had no usable depth steps.
3. **Survey with the Kinect from 2-3 spots**, then the PS3 Eye walk (workflow steps 4 and 5).
   It saves every keyframe's image and 16-bit depth under `config/survey_frames/<camera>/`. At
   the end it writes `config/survey_report.txt`. Numbers: rms px, per-marker sigma (cm), the
   depth bias (scale and offset with sigma), depth residuals by distance bin, and the fitted
   `a + b d^2` sigma curve.
4. **Cross-validation.** `python3 -m ledroom.survey resolve --cv 5` (also `--no-depth`,
   `--intrinsics-dir`). It re-detects every saved image and re-solves, so a better lens
   calibration later applies to old frames. Numbers: held-out reprojection RMS (px), held-out
   depth RMS (mm), per-marker spread across folds (cm, with a jackknife sigma). The held-out
   frames use only marker positions from the other folds, so this is a measure of predicting
   unseen views, not of the pose fit. `camera-live --mode survey --cv 5` prints the same at
   the end.
5. **Second independent survey for repeatability.** Leave the markers where they are; walk
   the room again from a different start with a separate keyframe file, `--keyframes config/survey_frames2.json
   --write`, copy `markers.survey.toml` aside, then
   `scripts/survey-compare first.toml second.toml`. Number: RMS and max 3-D difference in cm.
   Independent errors would each be about this divided by sqrt(2).
6. **Ruler checks.** Marker a's own side only tests the printed size (an input). Put two
   markers close together (under 25 cm between chosen points), measure the span with the
   ruler to 1 mm, and add to `config/survey.toml`:

       [[ruler]]
       name = "id1 to id5 centres"
       a = 1
       a_pt = "c"        # 0-3 is a corner, "c" the centre
       b = 5
       b_pt = "c"
       length_m = 0.187
       sigma_m = 0.001   # your reading error

   The report prints predicted against measured with the difference in sigma units. Also
   `check = ["z"]` on a marker whose height you trust (a marker on a door frame whose height
   is a known standard, say) leaves that coordinate free and compares the solution with it.
7. **Track static noise.** Put a source tag on the table, still, and
   `scripts/camera-live --camera ps3eye --mode track --log static.csv --temp-c 21`. Each
   CSV row carries the tag's position, its first-order sigma (from the camera pose fit and the
   tag's detection noise; see `ledroom/trackerr.py` for the approximation), the camera
   pose sigma, frame and status timestamps, the pose source (`markers` or `saved`; a saved
   pose has no sigma) and the standard deviation of the tag's position over a sliding 5 s
   window (`static_s*`). Numbers: the median `static_s*` is the measured noise; compare with
   `sx sy sz`. If they differ by a factor of 2 or more, pass the measured corner noise as
   `--px-sigma`.

Also built (all unverified on hardware; thresholds are in the log):

- **Detection screening.** A marker quad that is not convex, has a side under 20 px, or is seen
  more than 70 deg off face-on is rejected (survey and `resolve`); corners are sub-pixel refined.
- **Stationary keyframes.** Survey mode waits until the camera has been still (mean corner
  motion under 0.5 px for 0.5 s), averages those frames' corners and plane-fit depth, and uses
  sigma = std / sqrt(N), at least 0.1 px, divided by cos(view angle), as that keyframe's weight.
  Hold the camera still for a second at each spot.
- **Outliers and honesty.** Observations over the 99% chi2 point are dropped and the survey
  re-solved (3 rounds); dropped counts per marker and markers seen in only one keyframe
  ("WEAK") are reported; sigmas are scaled by the residual size when it exceeds the assumed
  noise. `python3 -m ledroom.survey resolve --bootstrap N` (default 100) resamples whole
  camera positions and prints a 95% interval per marker in cm.
- **Coverage.** Survey mode prints the markers that still need views (sigma over 2 cm or
  views spread under 20 deg); the report has the full table.
- **Soft constraints.** Given wall, floor and ceiling coordinates and shared-value ties are
  priors of 5 mm (`soft_sigma_m` in `survey.toml`, `sigma_m` on a marker) and the report lists
  the largest residuals.
- **Camera to array offset.** `config/cameras/<name>_array_offset.toml` (`x`, `y`, `z` in camera
  axes, metres, x right, y down, z forward; `yaw_deg`) moves the `[[array]]` snippet from the
  camera to the array centre. Defaults: Kinect 0, +0.03 (3 cm below the lens), 0; unverified, and
  logged as a gap. PS3 Eye 0, 0, 0: measure with the ruler from lens centre to array centre.
- **Second-order unknowns.** `resolve --refine-intrinsics` solves fx, fy, cx, cy, k1, k2 per
  camera with priors around the ChArUco fit; `--register` solves the depth-to-colour shift
  (dx, dy), observable only from obliquely seen markers. Treat a value inside its own sigma as
  no evidence.

Kinect warm-up: run the Kinect for at least 10 minutes before surveying (unverified: depth
drift while the sensor warms up has not been measured here).

Still assumed: the markers are flat and all four corners are taped; the survey has no
camera-clock modelling (frames are taken while still, so timing does not enter).

**Why depth to colour is not calibrated from infrared.** Registered depth uses the factory
registration, which ignores our own colour intrinsics, so depth can sit a few pixels off the
colour pixel (`depth-noise` estimates this shift). Calibrating it properly needs the depth
camera's own intrinsics, found from IR images of a board. The Kinect v1's video channel carries
either colour or IR, never both, so the bridge would have to stop colour (and with it
motion-watch and camera-live) while capturing IR, and the IR image is washed out by the
projector's dot pattern unless it is covered. We use plane fits over each marker's interior
(robust to a few pixels of shift) plus the depth scale and offset fitted in the survey, and
report the measured shift instead.

## 1. Print

    uv run --with opencv-python-headless scripts/aruco-print out/

Writes `markers_NN.png` (ids 0-9, 150 mm, Letter; `--paper a4`, `--size-mm`, `--ids`) and
`charuco.png` (the intrinsics board). Print at 100 %, no fit-to-page. Measure the black square
of a marker with a ruler.

## 2. Mount and measure the markers

Stick markers flat on walls (face into the room) or on the floor. Copy
`config/markers.example.toml` to `config/markers.toml`; set `size_m` to the measured side and
give each marker its `center = [x, y, z]` (the middle of the square; take it from the cameras,
not a tape: the survey above writes `config/markers.survey.toml`, and `scripts/camera-live
--mode pose` places a camera from markers already known) and
`kind`/`yaw_deg`: for a wall marker `yaw_deg` is the direction its face points (left wall 0,
bottom wall 90, right wall 180, top wall 270); for a floor marker, the direction of its top
edge. Use at least two markers visible at once, spread apart: one marker gives a looser pose.

## 3. Intrinsics, once per camera

Tape the ChArUco print to something flat. Hold it in front of the camera at different
distances and tilts:

    python3 -m ledroom.camcal intrinsics --device /dev/video41 --name kinect
    python3 -m ledroom.camcal intrinsics --device /dev/v4l/by-id/usb-OmniVision_Technologies__Inc._USB_Camera-B4.09.24.1-video-index0 --name eye

Fit guards (added after degenerate fits on the Pi: PS3 Eye fx 982 = 36 deg, k3 -12; Kinect
k1 0.36, k3 1.57): k3 is held at 0 (`--free-k3` fits it). After each kept view it prints what
is still missing: the four image edges (kept corners must come within 20 % of each), the four
quadrants, and at least 3 views with the board tilted over 20 deg. It keeps going past the view
count until nothing is missing (Ctrl-C solves with what it has). It refuses to save, and says
why, if coverage is still lacking or the fitted field of view is outside `--expect-hfov LO HI`
(use `50 80` for the PS3 Eye, `50 65` for the Kinect RGB); `--force` saves anyway. Move the
board to the corners and tilt it; a board held frontal in the centre cannot give a lens fit.

It keeps a frame when 8 or more board corners are seen and the board moved at least 25 px
since the kept frames, stops at 25, and writes `config/cameras/<name>.json`. Aim for an RMS
under about 0.5 px. Offline: `--image a.png b.png ...`.

## 4. Pose, after each move of a camera

    python3 -m ledroom.camcal pose --device /dev/video41 --name kinect --once

Prints position (x, y, z), yaw, pitch, mean reprojection error in px, the marker ids used, and
the `position` and `facing_deg` to put into `config/room.toml` (the camera's optical axis is
the mic array's broadside; room.toml is not edited for you). Without `--once` it loops at
about 2 Hz and writes `config/cameras/<name>_pose.json` on Ctrl-C. Reprojection error over
about 2 px means a wrong measurement in markers.toml or a bad intrinsics file. Offline:
`--image frame.png`.

## 5. Coverage and what-if placements

    uv run --with matplotlib scripts/camera-coverage coverage.png
    uv run --with matplotlib scripts/camera-coverage what.png --what-if eye 2.5 0.0 90

The plan shows each camera's horizontal field of view, the markers, and the quality of
localising a floor point from two cameras: the sine of the angle between the two viewing rays
(1 = perpendicular, best; 0 = parallel, grey = fewer than two cameras see it). The last line
prints the share of the floor seen by two cameras and the share with quality 0.7 or more.
`--what-if NAME X Y YAW` moves a camera virtually; compare the two printed lines.

## Devices on the Pi (2026-12-12)

The numbers below move between boots: on 2026-12-13 the Kinect had no RGB node and the PS3 Eye
was `/dev/video8`. Use `/dev/v4l/by-id/usb-OmniVision_Technologies__Inc._USB_Camera-B4.09.24.1-video-index0`
(`ledroom.calib.EYE_DEVICE`, the calibrate default) or check `v4l2-ctl --list-devices`.

On 2026-12-12 (one boot's numbering, not a fixed assignment) `/dev/video8` was Xbox NUI Camera
(Kinect RGB) and `/dev/video9` "USB Camera-B4.09.24.1" (PS3 Eye, raw Bayer GRBG). Checked
read-only that day: OpenCV (V4L2) opens the Eye (by that number then, by its by-id path now) and
returns a colour frame, shape (480, 640, 3); the driver negotiates YUYV and cv2 converts, so no
demosaic is needed (camera-live demosaics only if a 2-D frame arrives). Other nodes are
the CSI and codec devices; `/dev/video20-35` are the Pi 5's pispbe. Since the Kinect bridge
(below) the Kinect colour image is at `/dev/video40-42` and `/dev/video8` no longer exists.

## Kinect bridge (2026-12-12)

One process, `scripts/kinect-bridge` (service `kinect-bridge`), owns the Kinect camera through
libfreenect and republishes it, so several programs can read it at once:

| Output | Where | Readers |
|---|---|---|
| colour BGR24 640x480 | v4l2loopback `/dev/video40` (motion-watch), `41` (camera-live), `42` (spare) | `cv2.VideoCapture(path, CAP_V4L2)` |
| registered depth, uint16 mm, aligned to colour, 0 = no reading | `/dev/shm/kinect-depth`, layout in `ledroom/kinect_shm.py` | `kinect_shm.DepthReader().read()` gives (depth, frame counter, time) |

One loopback device per reader: v4l2loopback 0.15 lets only one capture opener set the format
and cv2 always does, so a second cv2 reader of one device fails with EBUSY. Take `/dev/video42`
(or add devices in `deploy/v4l2loopback.conf`) for anything new.

**Check it:** `systemctl status kinect-bridge` (the journal prints the frame rate every 30 s,
about 15/s); `python3 -c "from ledroom.kinect_shm import DepthReader as R; print(R().age_s())"`
from `~/ledroom` prints under 1 s; `scripts/camera-live --camera kinect ...` prints which
source it found (bridge, direct libfreenect, V4L2 colour only). The microphones are a separate
USB audio device and keep working (checked 2026-12-12: ledroom's levels kept moving).

**Set up on a fresh Pi:** `scripts/setup-kinect-bridge` (apt packages, the config files from
`deploy/`: v4l2loopback options and load-at-boot, a blacklist of `gspca_kinect`, the service).
**Revert to the kernel driver (colour only, no depth):** `scripts/setup-kinect-bridge --revert`,
then start `scripts/motion-watch --device 8`.
