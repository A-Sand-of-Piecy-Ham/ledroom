"""Wave mode: a 1D free-particle Schroedinger field on the strip, driven by audio.

Units: x runs over [0, 1] along the strip (dx = 1/N), hbar = 1. A packet with
wavenumber K moves at K / MASS strip-lengths per second, so the defaults
(K ~ 2*pi*8, MASS = 168) cross the strip in about 3 s, and a packet of width
WIDTH spreads to twice its size in about 2 * MASS * WIDTH**2 = 0.5 s.

step() is split-step Fourier: with no potential the kinetic propagator
exp(-i k^2 dt / 2m) is exact in k-space, so the only approximations are the
damping factors applied alongside it.
"""

from __future__ import annotations

import numpy as np

from .leds import hsv_to_rgb

MASS = 168.0  # kinetic mass; group velocity = k / MASS
K0 = 2.0 * np.pi * 8.0  # mean packet wavenumber (rad per strip length)
K_JITTER = 0.35  # relative spread of |k| between packets
WIDTH = 0.04  # packet sigma, strip lengths (~12 LEDs at N = 300)
GAMMA = 0.15  # uniform amplitude damping, 1/s
EDGE_FRACTION = 0.05  # absorbing ramp length at each end
EDGE_RATE = 40.0  # damping rate at the very end of the ramp, 1/s
THRESHOLD = 0.3  # a band level above this injects a packet
COOLDOWN_S = 0.25  # per-band minimum time between injections
AMPLITUDE = 1.1  # psi amplitude of a packet injected at level 1
SATURATION = 0.5  # s in brightness = 1 - exp(-|psi|^2 / s)
X_LO, X_HI = 0.1, 0.9  # strip span the bands are spread over


class WaveField:
    """Complex field psi over n points, advanced by step(dt, levels)."""

    def __init__(self, n: int, seed: int | None = None):
        self.n = int(n)
        self.psi = np.zeros(self.n, np.complex128)
        self._rng = np.random.default_rng(seed)
        self._x = (np.arange(self.n) + 0.5) / self.n
        self._k = 2.0 * np.pi * np.fft.fftfreq(self.n, d=1.0 / self.n)
        # Absorbing ramp: 0 inside, quadratic up to EDGE_RATE at each end.
        w = max(int(round(EDGE_FRACTION * self.n)), 1)
        d = np.minimum(np.arange(self.n), np.arange(self.n)[::-1])  # distance from nearest end
        ramp = np.clip(1.0 - d / w, 0.0, 1.0) ** 2
        self._rate = GAMMA + EDGE_RATE * ramp
        self._cache_dt = -1.0
        self._kin = np.ones(self.n, np.complex128)
        self._damp = np.ones(self.n)
        self._last_inject: dict[int, float] = {}
        self._t = 0.0

    def inject(self, x: float, amplitude: float, k: float) -> None:
        """Add a Gaussian packet centred at x (0..1) with wavenumber k and a random phase."""
        phase = self._rng.uniform(0.0, 2.0 * np.pi)
        env = np.exp(-0.5 * ((self._x - x) / WIDTH) ** 2)
        self.psi += amplitude * env * np.exp(1j * (k * (self._x - x) + phase))

    def step(self, dt: float, levels, onset: bool = False) -> None:
        """Advance dt seconds, injecting packets for bands above THRESHOLD (and,
        on onset, for the strongest band), then propagate and damp."""
        self._t += dt
        levels = np.asarray(levels, dtype=float).reshape(-1)
        nb = len(levels)
        if nb:
            strongest = int(np.argmax(levels)) if onset else -1
            for i in range(nb):
                lvl = float(levels[i])
                if lvl <= THRESHOLD and i != strongest:
                    continue
                if self._t - self._last_inject.get(i, -np.inf) < COOLDOWN_S:
                    continue
                self._last_inject[i] = self._t
                frac = i / (nb - 1) if nb > 1 else 0.5
                k = self._rng.choice((-1.0, 1.0)) * K0 * (1.0 + K_JITTER * self._rng.uniform(-1, 1))
                self.inject(X_LO + (X_HI - X_LO) * frac, AMPLITUDE * min(max(lvl, 0.2), 1.0), k)
        if abs(dt - self._cache_dt) > 1e-9:
            self._cache_dt = dt
            self._kin = np.exp(-0.5j * self._k**2 * dt / MASS)
            self._damp = np.exp(-self._rate * dt)
        self.psi = np.fft.ifft(np.fft.fft(self.psi) * self._kin) * self._damp

    def norm(self) -> float:
        """Integral of |psi|^2 over the strip."""
        return float(np.sum(np.abs(self.psi) ** 2) / self.n)

    def render(self) -> np.ndarray:
        """(n, 3) uint8: brightness 1 - exp(-|psi|^2 / SATURATION), hue from arg(psi)."""
        p = np.abs(self.psi) ** 2
        v = 1.0 - np.exp(-p / SATURATION)
        h = np.angle(self.psi) / (2.0 * np.pi)
        return hsv_to_rgb(h, 1.0, v)
