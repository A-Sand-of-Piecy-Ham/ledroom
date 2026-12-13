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
4. **Survey with the Kinect (it has depth).** Depth needs libfreenect, which is not installed
   on the Pi as of 2026-12-12: `scripts/camera-live --driver-help` prints the commands
   (`apt install libfreenect0.5t64 libfreenect-dev`, stop `motion-watch`, unload
   `gspca_kinect`). Run them yourself; the tool never does. Then
   `scripts/camera-live --camera kinect --mode survey --write` and open `http://smallpi:8438/`.
   Walk the camera slowly along each wall, the floor and the ceiling markers, so that every view
   shows two or more markers and neighbouring views share a marker. Each view must show a wall
   marker (floor and ceiling markers alone cannot fix the orientation and are dropped). It
   prints the solution every 3 keyframes: stop when every sigma is a few cm and no id is flagged
   UNDETERMINED. Ctrl-C solves once more and writes `config/markers.survey.toml`. Without
   libfreenect, the same command runs RGB-only through V4L2 (stop `motion-watch` first): it
   still solves, with looser sigma.
5. **Survey with the PS3 Eye.** `scripts/camera-live --camera ps3eye --mode survey --write`.
   It adds its frames to `config/survey_frames.json` (the Kinect's are kept), so the solution
   uses both cameras. Aim for views that connect marker groups the Kinect saw apart.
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
9. **Driver switching.** Only the Kinect camera needs it (libfreenect for depth, V4L2 for
   `motion-watch`): `scripts/camera-live --driver-help`. The PS3 Eye needs nothing.

**Send back:** `config/markers.survey.toml`, `config/survey_frames.json`, the text of the last
survey report (rms px, shared values with sigma, any UNDETERMINED line), `plan.png`,
`config/cameras/*.json`, the track CSV, and a note of whether depth was on (the overlay says
`depth: on`).

What the numbers mean: `rms` is the mean pixel error of the fit (about 0.3-0.5 px is
healthy); sigma is the 1-sigma uncertainty in cm from the fit's covariance (huge = nothing in
the data fixes that value); `UNDETERMINED` lists ids or shared values over 0.5 m. Unverified
on hardware: the Kinect depth path (ctypes enums), and the survey on real frames; it is tested
on rendered and synthetic views only (`tests/test_survey.py`).

## 1. Print

    uv run --with opencv-python-headless scripts/aruco-print out/

Writes `markers_NN.png` (ids 0-9, 150 mm, Letter; `--paper a4`, `--size-mm`, `--ids`) and
`charuco.png` (the intrinsics board). Print at 100 %, no fit-to-page. Measure the black square
of a marker with a ruler.

## 2. Mount and measure the markers

Stick markers flat on walls (face into the room) or on the floor. Copy
`config/markers.example.toml` to `config/markers.toml`; set `size_m` to the measured side and
give each marker its `center = [x, y, z]` (tape measure, to the middle of the square) and
`kind`/`yaw_deg`: for a wall marker `yaw_deg` is the direction its face points (left wall 0,
bottom wall 90, right wall 180, top wall 270); for a floor marker, the direction of its top
edge. Use at least two markers visible at once, spread apart: one marker gives a looser pose.

## 3. Intrinsics, once per camera

Tape the ChArUco print to something flat. Hold it in front of the camera at different
distances and tilts:

    python3 -m ledroom.camcal intrinsics --device /dev/video8 --name kinect
    python3 -m ledroom.camcal intrinsics --device /dev/video9 --name eye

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

    python3 -m ledroom.camcal pose --device /dev/video8 --name kinect --once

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

`/dev/video8` Xbox NUI Camera (Kinect RGB); `/dev/video9` "USB Camera-B4.09.24.1" (PS3 Eye,
raw Bayer GRBG). Checked read-only on 2026-12-12: OpenCV (V4L2) opens `/dev/video9` and
returns a colour frame, shape (480, 640, 3); the driver negotiates YUYV and cv2 converts, so no
demosaic is needed (camera-live demosaics only if a 2-D frame arrives). `/dev/video8` cannot be
opened while `motion-watch` holds it. libfreenect is not installed on the Pi. Other nodes are
the CSI and codec devices.
