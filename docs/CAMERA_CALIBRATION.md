# Camera calibration from ArUco markers

The cameras (Kinect RGB, PS3 Eye) find their own position and heading in the room from
printed markers. Then `scripts/camera-coverage` shows which placements localise well.
Code: `ledroom/camcal.py`. Needs OpenCV: `uv sync --extra camera`, or on the Pi the system
`python3` (cv2 4.10).

Room frame: metres, x/y on the floor, z up, angles degrees counter-clockwise from +x.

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
raw Bayer GRBG; whether OpenCV demosaics it is unverified). Other nodes are the CSI and
codec devices.
