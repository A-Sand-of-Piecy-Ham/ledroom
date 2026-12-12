"""Builds hal.wav once, on the Windows PC: HAL's line plus a drone and stingers.

Standard library only (Python 3.14 on Windows, no numpy needed). The track is
laid against the lights' timeline (ledroom.effects HAL_*): both start at the same
event, 0 s = the trigger. Every sound but the spoken line is synthesised here:
nothing is copied audio. Stubs for M14; only the synth and file helpers are
tested, speech and main need Windows.

    python pc\\render_hal_audio.py --out hal.wav
"""

from __future__ import annotations

RATE = 22050  # Hz, mono, 16-bit
LINE = "I'm sorry Max, but I'm afraid I cannot let you do that."
FLASH_START_S = 1.5  # first red flash; keep equal to ledroom.effects.HAL_DARK_S
TOTAL_S = 34.5  # keep equal to ledroom.effects.HAL_TOTAL_S
FLASH_PERIOD_S = 1.0  # one flash per second, three of them


def drone(duration_s: float, rate: int = RATE, f0: float = 55.0) -> list[float]:
    """A low unsettling hum. round(duration_s * rate) samples. Stationary (no
    fade, no tremolo): x = a (sin(2 pi f0 t) + 0.5 sin(2 pi 1.498 f0 t) + 0.25
    sin(2 pi 2.01 f0 t)), with a chosen so the peak is 0.3 (within 1%)."""
    raise NotImplementedError("M14: drone")


def stinger(rate: int = RATE, duration_s: float = 0.6, f0: float = 110.0) -> list[float]:
    """A short ominous hit for one flash: round(duration_s * rate) samples; a
    detuned pair of tones at f0 and 1.06 f0 plus noise from random.Random(437)
    (so two calls are equal), under an exponential decay. Peak between 0.5 and
    0.9; the rms of the first tenth is greater than the rms of the last tenth."""
    raise NotImplementedError("M14: stinger")


def pitch_down(samples: list[float], factor: float = 0.9) -> list[float]:
    """Slow the voice by resampling: factor < 1 lowers pitch and lengthens.
    Output length round(len(samples) / factor); linear interpolation at source
    position j * factor. No output sample exceeds the input's peak."""
    raise NotImplementedError("M14: pitch_down")


def reverb(
    samples: list[float], rate: int = RATE, decay: float = 0.3, tail_s: float = 0.4
) -> list[float]:
    """A short room: the dry signal plus three feedforward echoes at 37, 53 and
    71 ms, gains decay, decay^2, decay^3. Output length len(samples) +
    round(tail_s * rate); out[0] equals samples[0] (echoes arrive later)."""
    raise NotImplementedError("M14: reverb")


def mix(parts: list[tuple[float, list[float]]], total_s: float, rate: int = RATE) -> list[float]:
    """Sum clips onto one timeline: part (start_s, samples) is added from index
    round(start_s * rate); anything past round(total_s * rate) is cut. Length is
    round(total_s * rate). If the peak of the sum exceeds 0.95, the whole mix is
    scaled by 0.95 / peak (never clipped); otherwise it is returned unchanged."""
    raise NotImplementedError("M14: mix")


def build_track(
    voice: list[float],
    rate: int = RATE,
    flash_start_s: float = FLASH_START_S,
    total_s: float = TOTAL_S,
) -> list[float]:
    """The whole track: voice at 0 s, a drone over all of total_s, and one stinger
    at each of flash_start_s + k * FLASH_PERIOD_S for k = 0, 1, 2. Mixed with
    mix() (peak <= 0.95, length round(total_s * rate)). Known gap: the line is
    about 3 s long, so it overlaps the first flash; if Checkpoint D finds that
    wrong, raise ledroom.effects.HAL_DARK_S and FLASH_START_S together."""
    raise NotImplementedError("M14: build_track")


def write_wav(path: str, samples: list[float], rate: int = RATE) -> None:
    """Mono 16-bit PCM WAV via the wave module: each sample clipped to [-1, 1]
    and stored as round(x * 32767)."""
    raise NotImplementedError("M14: write_wav")


def read_wav(path: str) -> tuple[list[float], int]:
    """Read a mono 16-bit WAV: (samples as x / 32767 floats, rate). Raises
    ValueError for any other format."""
    raise NotImplementedError("M14: read_wav")


def synthesize_speech(
    text: str, out_path: str, voice: str = "Microsoft David Desktop", rate: int = -4
) -> None:
    """Windows only: run PowerShell with System.Speech.Synthesis.SpeechSynthesizer
    (voice, Rate = rate, -10..10, slow and flat) writing a WAV to out_path via
    SetOutputToWaveFile; text goes in through an environment variable or stdin,
    never pasted into the command line (the apostrophe in "I'm"). Raises OSError
    when PowerShell fails. Never run by tests."""
    raise NotImplementedError("M14: synthesize_speech")


def main(argv: list[str] | None = None) -> int:
    """CLI: --out (default hal.wav beside this file). synthesize_speech(LINE) to a
    temp WAV, read_wav, pitch_down, reverb, build_track, write_wav; prints the
    output path and its duration. Returns 0, or 1 with a message when the speech
    step fails."""
    raise NotImplementedError("M14: main")


if __name__ == "__main__":
    raise SystemExit(main())
