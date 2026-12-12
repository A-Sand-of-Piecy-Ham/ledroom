"""Pong on the strip, played by swinging at the Kinect's depth image. Stubs for M15.

Pure state and functions only: no clock, no Kinect, no randomness. The app
(app.py) owns the clock and the depth source and calls these once per frame.

Geometry: the strip is a line of LEDs 0..count-1. The left player defends the
LED 0 end, the right player the LED count-1 end. Positions are floats in LEDs,
speeds in LEDs per second, times in seconds.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# Tuning, one place. All of these are first guesses for Checkpoint D to retune.
ZONE_LEDS = 40  # the end zone in which a swing can return the ball
SERVE_SPEED = 80.0  # LEDs/s at a serve
MAX_SPEED = 300.0  # cap on |velocity|
RETURN_GAIN = 1.08  # speed multiplier on each return
SERVE_DELAY_S = 2.0  # from a point (or a new game) to the next serve
MISS_FLASH_S = 0.5  # how long the loser's end flashes red
TAIL_LEDS = 8  # ball tail length
MAX_SCORE_DOTS = 9
SWING_K = 3.0  # SwingDetector: a swing is energy above SWING_K x the running median
SWING_MIN_ENERGY = 8.0  # ... and above this floor, mm of mean |depth change| per frame
SWING_HISTORY = 60  # frames the running median looks back
TINT_LEFT = (0, 0, 30)  # dim zone tints
TINT_RIGHT = (0, 30, 0)
BALL_COLOR = (255, 255, 255)
DOT_LEFT = (0, 120, 255)
DOT_RIGHT = (0, 255, 120)
MISS_COLOR = (255, 0, 0)


@dataclass(frozen=True)
class PongState:
    """One moment of a game; step returns a new one, never mutates.

    ball: position in LEDs (float; it may sit outside 0..count-1 only inside
        the step that scores).
    vel: LEDs/s, positive toward LED count-1. 0 while serve_timer > 0.
    scores: (left, right) points.
    serve_timer: seconds until the next serve; 0 while the ball is in play.
    serve_dir: +1 or -1, the direction the next serve goes (toward the player
        who did not score, so the one who just missed gets the ball).
    miss_side: 0 if the left player just lost a point, 1 if the right, None
        before any point. miss_age: seconds since that point (render flashes
        the loser's end while it is under MISS_FLASH_S).
    """

    ball: float
    vel: float
    scores: tuple[int, int] = (0, 0)
    serve_timer: float = 0.0
    serve_dir: int = 1
    miss_side: int | None = None
    miss_age: float = 0.0


def new_game(count: int) -> PongState:
    """A fresh game: ball at (count - 1) / 2, vel 0, scores (0, 0),
    serve_timer SERVE_DELAY_S, serve_dir +1, no miss. (render("pong") with no
    state shows this.)"""
    raise NotImplementedError("M15: new_game")


def zone_masks(
    shape: tuple[int, int] = (480, 640), split: float = 0.4, flip: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (rows, cols) masks of each player's part of the depth image.

    left = columns [0, round(split * cols)); right = columns [cols -
    round(split * cols), cols); the middle is nobody's. With flip=True the two
    masks are swapped (the Kinect hangs mirrored). left is the player who
    defends LED 0. All rows are included.
    """
    raise NotImplementedError("M15: zone_masks")


def swing_energy(
    depth_prev: np.ndarray,
    depth: np.ndarray,
    zone_mask: np.ndarray,
    near_mm: int = 500,
    far_mm: int = 3500,
) -> float:
    """How much moved in one zone between two depth frames, in millimetres.

    depth_prev, depth: (480, 640) uint16 depth in mm, 0 = no reading. A pixel is
    valid when zone_mask is True and both frames read near_mm <= d <= far_mm.
    Returns the mean of |depth - depth_prev| (computed in a signed type, so no
    uint16 wrap-around) over valid pixels; 0.0 when none is valid. Identical
    frames give 0.0.
    """
    raise NotImplementedError("M15: swing_energy")


class SwingDetector:
    """Adaptive per-zone swing threshold. One instance per player.

    update(energy) -> bool: True when energy > max(k * median(previous
    energies, up to `history` of them), min_energy). The median ignores the
    current value; with no history only min_energy applies. Then energy is
    appended to the history either way. So a room that is constantly busy
    stops triggering, and a quiet one reacts to a small swing.
    """

    def __init__(
        self,
        k: float = SWING_K,
        min_energy: float = SWING_MIN_ENERGY,
        history: int = SWING_HISTORY,
    ):
        self._k = k
        self._min_energy = min_energy
        self._energies: deque[float] = deque(maxlen=history)

    def update(self, energy: float) -> bool:
        raise NotImplementedError("M15: SwingDetector.update")


def step(
    state: PongState,
    dt: float,
    swing_left: bool,
    swing_right: bool,
    count: int,
    zone: int = ZONE_LEDS,
) -> PongState:
    """Advance the game by dt seconds. Order within one call:

    1. miss_age += dt when a miss is recorded.
    2. If serve_timer > 0: serve_timer -= dt; when it reaches 0 or less it
       becomes 0 and vel = serve_dir * SERVE_SPEED; the ball does not move this
       call. Return.
    3. Returns: a swing_left while ball < zone and vel < 0 sets vel =
       min(-vel * RETURN_GAIN, MAX_SPEED) (so it now moves toward +); a
       swing_right while ball > count - 1 - zone and vel > 0 sets vel =
       -min(vel * RETURN_GAIN, MAX_SPEED). Swings anywhere else, or at a ball
       moving away, do nothing.
    4. ball += vel * dt.
    5. If ball < 0: right scores; if ball > count - 1: left scores. A point sets
       scores, miss_side (the side that lost: 0 for left, 1 for right), miss_age
       0, ball (count - 1) / 2, vel 0, serve_timer SERVE_DELAY_S, serve_dir
       toward the loser (-1 if left lost, +1 if right lost).
    dt <= 0 changes nothing but returns an equal state.
    """
    raise NotImplementedError("M15: step")


def render_pong(state: PongState, count: int, zone: int = ZONE_LEDS) -> np.ndarray:
    """The game as one (count, 3) uint8 frame, layered in this order (later wins):

    1. zone tints: LEDs [0, zone) TINT_LEFT, LEDs [count - zone, count) TINT_RIGHT.
    2. miss flash: while miss_age < MISS_FLASH_S, the loser's zone is MISS_COLOR
       scaled by 1 - miss_age / MISS_FLASH_S (rounded).
    3. score dots: left score s0 lights LEDs 1, 3, 5, ... (s0 of them, at most
       MAX_SCORE_DOTS) in DOT_LEFT; right score likewise from LED count - 2
       downward in DOT_RIGHT.
    4. ball tail: for k = 1..TAIL_LEDS, the LED k steps behind the ball (opposite
       to vel; none when vel == 0) is BALL_COLOR * (1 - k / (TAIL_LEDS + 1)).
    5. the ball: LED round(ball) clipped into 0..count-1 is BALL_COLOR.
    Ball and tail are drawn even while serve_timer > 0 (the ball waits at the
    centre).
    """
    raise NotImplementedError("M15: render_pong")
