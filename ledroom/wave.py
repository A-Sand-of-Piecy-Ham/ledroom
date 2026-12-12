"""Wave and bloom modes: 1D Schroedinger fields on the strip, driven by audio.

Units: x runs over [0, 1] along the strip (dx = 1/N), hbar = 1.

"wave" (WaveField): one complex field. A packet with wavenumber K moves at
K / MASS strip-lengths per second, so the defaults (K ~ 2*pi*8, MASS = 168)
cross the strip in about 3 s. Hue = phase. With the focusing nonlinearity G on
(i psi_t = -psi_xx / 2m - G |psi|^2 psi) a packet holds its shape as a bright
soliton instead of spreading.

"bloom" (BloomField): one linear field per frequency band, packets injected
with zero mean momentum. They stay where they were injected and widen
symmetrically, sigma(t) = sigma0 * sqrt(1 + (t / tau)^2), tau = 2 * m * sigma0^2.

Both step with split-step Fourier: the kinetic propagator exp(-i k^2 dt / 2m)
is exact in k-space, so the only approximations are the damping factors, and
(wave only) the Strang splitting of the nonlinear phase. Brightness is
proportional to |psi|^2 against a running peak (PeakNormalizer); BandTrigger
decides when a band injects a packet.
"""

from __future__ import annotations

import numpy as np

from .leds import hsv_to_rgb

MASS = 168.0  # wave: kinetic mass; group velocity = k / MASS
K0 = 2.0 * np.pi * 8.0  # mean packet wavenumber (rad per strip length)
K_JITTER = 0.35  # relative spread of |k| between packets
WIDTH = 0.04  # packet psi envelope exp(-x^2 / 2 WIDTH^2), strip lengths (~12 LEDs at N = 300)
GAMMA = 0.15  # uniform amplitude damping, 1/s
EDGE_FRACTION = 0.05  # absorbing ramp length at each end
EDGE_RATE = 40.0  # damping rate at the very end of the ramp, 1/s
THRESHOLD = 0.3  # a band level crossing this upward injects a packet
REARM_FRACTION = 0.7  # a band re-arms after falling below REARM_FRACTION * THRESHOLD
COOLDOWN_S = 0.25  # per-band minimum time between injections
BROADBAND_MIN = 4  # this many bands crossing in one step is a clap: inject nothing
AMPLITUDE = 1.1  # psi amplitude of a packet injected at level 1
X_LO, X_HI = 0.2, 0.8  # strip span the bands are spread over
FLOOR = 0.06  # brightness below this fraction of the running peak is black
REF_DECAY_S = 3.0  # time constant of the running peak of |psi|^2
REF_MIN = 0.5  # running-peak floor: a lone faint packet (|psi|^2 ~ 0.1) is not stretched to full

# Soliton: for i psi_t = -psi_xx / (2 MASS) - G |psi|^2 psi, the bright soliton
# psi = A sech(x / w) has w = 1 / (A sqrt(G MASS)), i.e. G = 1 / (MASS A^2 w^2).
# Choose A = 1 (a full-level packet) and w = sqrt(pi) * WIDTH / 2, the sech with
# the same integral of |psi|^2 as the injected Gaussian (2 A^2 w = sqrt(pi) A^2 WIDTH).
# G = 0 gives the linear field back.
G = 1.0 / (MASS * (np.sqrt(np.pi) * WIDTH / 2.0) ** 2)

# Bloom: free Gaussian |psi|^2 has std sigma(t) = BLOOM_SIGMA * sqrt(1 + (t / tau)^2),
# tau = 2 * BLOOM_MASS * BLOOM_SIGMA^2 = 0.6 s. A packet is about doubled at 1 s and
# is ~5 times its first width by 3 s.
BLOOM_SIGMA = 0.03  # std of |psi|^2 at injection, strip lengths (~9 LEDs at N = 300)
BLOOM_TAU_S = 0.6
BLOOM_MASS = BLOOM_TAU_S / (2.0 * BLOOM_SIGMA**2)
BLOOM_BANDS = 7  # fields kept, one per frequency band
BLOOM_HUE_SPAN = 0.75  # band b has hue b / B * BLOOM_HUE_SPAN, as effects.spectrum draws bars


def _damping_rate(n: int) -> np.ndarray:
    """Per-point damping rate: GAMMA inside, quadratic ramp up to EDGE_RATE at each end."""
    w = max(int(round(EDGE_FRACTION * n)), 1)
    d = np.minimum(np.arange(n), np.arange(n)[::-1])  # distance from nearest end
    ramp = np.clip(1.0 - d / w, 0.0, 1.0) ** 2
    return GAMMA + EDGE_RATE * ramp


class BandTrigger:
    """Rising-edge detector for band levels, with cooldown and broadband guard.

    update(t, levels) returns the bands that should inject now. A band fires when
    its level crosses THRESHOLD upward while armed, and re-arms only after falling
    below REARM_FRACTION * THRESHOLD, so a held level fires once. A band is
    disarmed by every crossing, fired or not. If BROADBAND_MIN or more bands cross
    in the same step (a clap), none fire. A band fires at most once per COOLDOWN_S.
    """

    def __init__(self) -> None:
        self._armed = np.zeros(0, bool)
        self._last = np.zeros(0)

    def update(self, t: float, levels) -> list[int]:
        lv = np.asarray(levels, dtype=float).reshape(-1)
        if len(lv) != len(self._armed):
            self._armed = np.ones(len(lv), bool)
            self._last = np.full(len(lv), -np.inf)
        above = lv > THRESHOLD
        crossed = self._armed & above
        self._armed = (self._armed & ~above) | (lv < REARM_FRACTION * THRESHOLD)
        if int(crossed.sum()) >= BROADBAND_MIN:
            return []
        fire = [int(i) for i in np.flatnonzero(crossed) if t - self._last[i] >= COOLDOWN_S]
        for i in fire:
            self._last[i] = t
        return fire


class PeakNormalizer:
    """Maps |psi|^2 to brightness: v = clip((p / ref - FLOOR) / (1 - FLOOR), 0, 1).

    ref is a running peak: ref = max(ref * exp(-dt / REF_DECAY_S), max(p), REF_MIN),
    so brightness is proportional to |psi|^2 and the strongest point sits at 1.
    """

    def __init__(self) -> None:
        self.ref = REF_MIN

    def update(self, dt: float, p: np.ndarray) -> None:
        peak = float(p.max()) if p.size else 0.0
        self.ref = max(self.ref * float(np.exp(-dt / REF_DECAY_S)), peak, REF_MIN)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return np.clip((p / self.ref - FLOOR) / (1.0 - FLOOR), 0.0, 1.0)


class WaveField:
    """Complex field psi over n points, advanced by step(dt, levels)."""

    def __init__(self, n: int, seed: int | None = None, g: float | None = None):
        """g is the focusing nonlinearity (default G; 0 = linear free particle)."""
        self.n = int(n)
        self.g = G if g is None else float(g)
        self.psi = np.zeros(self.n, np.complex128)
        self._rng = np.random.default_rng(seed)
        self._x = (np.arange(self.n) + 0.5) / self.n
        self._k = 2.0 * np.pi * np.fft.fftfreq(self.n, d=1.0 / self.n)
        self._rate = _damping_rate(self.n)
        self._cache_dt = -1.0
        self._kin = np.ones(self.n, np.complex128)
        self._damp = np.ones(self.n)
        self._trigger = BandTrigger()
        self._norm = PeakNormalizer()
        self._t = 0.0

    def inject(self, x: float, amplitude: float, k: float) -> None:
        """Add a Gaussian packet centred at x (0..1) with wavenumber k and a random phase."""
        phase = self._rng.uniform(0.0, 2.0 * np.pi)
        env = np.exp(-0.5 * ((self._x - x) / WIDTH) ** 2)
        self.psi += amplitude * env * np.exp(1j * (k * (self._x - x) + phase))

    def step(self, dt: float, levels) -> None:
        """Advance dt seconds: inject a packet for each band that just crossed
        THRESHOLD, then propagate (kinetic + nonlinear phase) and damp."""
        self._t += dt
        levels = np.asarray(levels, dtype=float).reshape(-1)
        nb = len(levels)
        for i in self._trigger.update(self._t, levels):
            frac = i / (nb - 1) if nb > 1 else 0.5
            k = self._rng.choice((-1.0, 1.0)) * K0 * (1.0 + K_JITTER * self._rng.uniform(-1, 1))
            amp = AMPLITUDE * min(max(float(levels[i]), 0.2), 1.0)
            self.inject(X_LO + (X_HI - X_LO) * frac, amp, k)
        if abs(dt - self._cache_dt) > 1e-9:
            self._cache_dt = dt
            self._kin = np.exp(-0.5j * self._k**2 * dt / MASS)
            self._damp = np.exp(-self._rate * dt)
        psi = self.psi
        if self.g:  # Strang: half nonlinear phase, kinetic, half nonlinear phase
            psi = psi * np.exp(0.5j * self.g * dt * (psi.real**2 + psi.imag**2))
        psi = np.fft.ifft(np.fft.fft(psi) * self._kin)
        if self.g:
            psi = psi * np.exp(0.5j * self.g * dt * (psi.real**2 + psi.imag**2))
        self.psi = psi * self._damp
        self._norm.update(dt, psi.real**2 + psi.imag**2)

    def norm(self) -> float:
        """Integral of |psi|^2 over the strip."""
        return float(np.sum(np.abs(self.psi) ** 2) / self.n)

    def brightness(self) -> np.ndarray:
        """Per-LED brightness in 0..1, proportional to |psi|^2 (PeakNormalizer)."""
        return self._norm(np.abs(self.psi) ** 2)

    def render(self) -> np.ndarray:
        """(n, 3) uint8: brightness from brightness(), hue from arg(psi)."""
        h = np.angle(self.psi) / (2.0 * np.pi)
        return hsv_to_rgb(h, 1.0, self.brightness())


class BloomField:
    """One linear complex field per band; zero-momentum packets that widen in place."""

    def __init__(self, n: int, seed: int | None = None, bands: int = BLOOM_BANDS):
        self.n = int(n)
        self.bands = int(bands)
        self.psi = np.zeros((self.bands, self.n), np.complex128)
        self._rng = np.random.default_rng(seed)
        self._x = (np.arange(self.n) + 0.5) / self.n
        self._k = 2.0 * np.pi * np.fft.fftfreq(self.n, d=1.0 / self.n)
        self._rate = _damping_rate(self.n)
        self._cache_dt = -1.0
        self._kin = np.ones(self.n, np.complex128)
        self._damp = np.ones(self.n)
        self._trigger = BandTrigger()
        self._norm = PeakNormalizer()
        self._t = 0.0
        hue = np.arange(self.bands) / self.bands * BLOOM_HUE_SPAN
        self._colors = hsv_to_rgb(hue, 1.0, 1.0).astype(float) / 255.0  # (bands, 3)

    def centre(self, band: int) -> float:
        """Strip position (0..1) where the band's packets are injected."""
        frac = band / (self.bands - 1) if self.bands > 1 else 0.5
        return X_LO + (X_HI - X_LO) * frac

    def inject(self, band: int, amplitude: float) -> None:
        """Add a zero-momentum Gaussian (|psi|^2 std BLOOM_SIGMA) with a random phase to a band."""
        phase = self._rng.uniform(0.0, 2.0 * np.pi)
        env = np.exp(-(((self._x - self.centre(band)) / (2.0 * BLOOM_SIGMA)) ** 2))
        self.psi[band] += amplitude * env * np.exp(1j * phase)

    def step(self, dt: float, levels) -> None:
        """Advance dt seconds: inject for bands that just crossed THRESHOLD, spread, damp."""
        self._t += dt
        levels = np.asarray(levels, dtype=float).reshape(-1)
        for i in self._trigger.update(self._t, levels):
            if i < self.bands:
                self.inject(i, AMPLITUDE * min(max(float(levels[i]), 0.2), 1.0))
        if abs(dt - self._cache_dt) > 1e-9:
            self._cache_dt = dt
            self._kin = np.exp(-0.5j * self._k**2 * dt / BLOOM_MASS)
            self._damp = np.exp(-self._rate * dt)
        self.psi = np.fft.ifft(np.fft.fft(self.psi, axis=1) * self._kin, axis=1) * self._damp
        self._norm.update(dt, self.density())

    def density(self) -> np.ndarray:
        """|sum over bands of psi|^2 per point: interference where bands overlap."""
        total = self.psi.sum(axis=0)
        return total.real**2 + total.imag**2

    def norm(self) -> float:
        """Sum over bands of the integral of |psi_b|^2 over the strip."""
        return float(np.sum(np.abs(self.psi) ** 2) / self.n)

    def brightness(self) -> np.ndarray:
        """Per-LED brightness in 0..1 from the interfering sum (PeakNormalizer)."""
        return self._norm(self.density())

    def render(self) -> np.ndarray:
        """(n, 3) uint8: brightness from brightness(); colour is the band hues
        blended with weights |psi_b|^2."""
        w = np.abs(self.psi) ** 2  # (bands, n)
        tot = w.sum(axis=0)
        rgb = (self._colors.T @ w) / np.maximum(tot, 1e-30)  # (3, n), weighted mean colour
        out = rgb.T * self.brightness()[:, None]
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
