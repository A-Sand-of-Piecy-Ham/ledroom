"""Builds hal.wav once, on the Windows PC: HAL's line plus a drone and stingers.

Standard library only (Python 3.14 on Windows, no numpy needed). The track is
laid against the lights' timeline (ledroom.effects HAL_*): both start at the same
event, 0 s = the trigger. Every sound but the spoken line is synthesised here:
nothing is copied audio. Only the synth and file helpers are tested, speech and
main need Windows.

    python pc\\render_hal_audio.py --out hal.wav
"""

from __future__ import annotations

import argparse
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

RATE = 22050  # Hz, mono, 16-bit
LINE = "I'm sorry Max, but I'm afraid I cannot let you do that."
FLASH_START_S = 5.0  # first red flash; keep equal to ledroom.effects.HAL_DARK_S
TOTAL_S = 38.0  # keep equal to ledroom.effects.HAL_TOTAL_S
FLASH_PERIOD_S = 1.0  # one flash per second, three of them


def drone(duration_s: float, rate: int = RATE, f0: float = 55.0) -> list[float]:
    """A low unsettling hum. round(duration_s * rate) samples. Stationary (no
    fade, no tremolo): x = a (sin(2 pi f0 t) + 0.5 sin(2 pi 1.498 f0 t) + 0.25
    sin(2 pi 2.01 f0 t)), with a chosen so the peak is 0.3 (within 1%)."""
    n = round(duration_s * rate)
    w = 2 * math.pi
    raw = []
    for i in range(n):
        t = i / rate
        raw.append(
            math.sin(w * f0 * t)
            + 0.5 * math.sin(w * 1.498 * f0 * t)
            + 0.25 * math.sin(w * 2.01 * f0 * t)
        )
    peak = max((abs(v) for v in raw), default=0.0)
    if peak == 0.0:
        return raw
    a = 0.3 / peak
    return [a * v for v in raw]


def stinger(rate: int = RATE, duration_s: float = 0.6, f0: float = 110.0) -> list[float]:
    """A short ominous hit for one flash: round(duration_s * rate) samples; a
    detuned pair of tones at f0 and 1.06 f0 plus noise from random.Random(437)
    (so two calls are equal), under an exponential decay. Peak between 0.5 and
    0.9; the rms of the first tenth is greater than the rms of the last tenth."""
    n = round(duration_s * rate)
    rng = random.Random(437)
    tau = duration_s / 2.5
    w = 2 * math.pi
    raw = []
    for i in range(n):
        t = i / rate
        tone = math.sin(w * f0 * t) + math.sin(w * 1.06 * f0 * t)
        raw.append((tone + 0.3 * rng.uniform(-1.0, 1.0)) * math.exp(-t / tau))
    peak = max((abs(v) for v in raw), default=0.0)
    if peak == 0.0:
        return raw
    a = 0.9 / peak
    return [a * v for v in raw]


def pitch_down(samples: list[float], factor: float = 0.9) -> list[float]:
    """Slow the voice by resampling: factor < 1 lowers pitch and lengthens.
    Output length round(len(samples) / factor); linear interpolation at source
    position j * factor. No output sample exceeds the input's peak."""
    n = len(samples)
    if n == 0:
        return []
    out = []
    for j in range(round(n / factor)):
        pos = j * factor
        i = min(int(pos), n - 1)
        frac = pos - i
        nxt = min(i + 1, n - 1)
        out.append(samples[i] * (1.0 - frac) + samples[nxt] * frac if frac < 1.0 else samples[nxt])
    return out


def reverb(
    samples: list[float], rate: int = RATE, decay: float = 0.3, tail_s: float = 0.4
) -> list[float]:
    """A short room: the dry signal plus three feedforward echoes at 37, 53 and
    71 ms, gains decay, decay^2, decay^3. Output length len(samples) +
    round(tail_s * rate); out[0] equals samples[0] (echoes arrive later)."""
    out = list(samples) + [0.0] * round(tail_s * rate)
    for k, ms in enumerate((37, 53, 71), start=1):
        delay = round(ms / 1000 * rate)
        gain = decay**k
        for i, x in enumerate(samples):
            if i + delay < len(out):
                out[i + delay] += gain * x
    return out


def mix(parts: list[tuple[float, list[float]]], total_s: float, rate: int = RATE) -> list[float]:
    """Sum clips onto one timeline: part (start_s, samples) is added from index
    round(start_s * rate); anything past round(total_s * rate) is cut. Length is
    round(total_s * rate). If the peak of the sum exceeds 0.95, the whole mix is
    scaled by 0.95 / peak (never clipped); otherwise it is returned unchanged."""
    total = round(total_s * rate)
    out = [0.0] * total
    for start_s, clip in parts:
        start = round(start_s * rate)
        for i, x in enumerate(clip[: max(total - start, 0)]):
            out[start + i] += x
    peak = max((abs(v) for v in out), default=0.0)
    if peak > 0.95:
        scale = 0.95 / peak
        out = [v * scale for v in out]
    return out


def build_track(
    voice: list[float],
    rate: int = RATE,
    flash_start_s: float = FLASH_START_S,
    total_s: float = TOTAL_S,
) -> list[float]:
    """The whole track: voice at 0 s, a drone over all of total_s, and one stinger
    at each of flash_start_s + k * FLASH_PERIOD_S for k = 0, 1, 2. Mixed with
    mix() (peak <= 0.95, length round(total_s * rate)). The line (about 4.5 s)
    ends before the first flash now that HAL_DARK_S is 5.0."""
    hit = stinger(rate)
    parts = [(0.0, voice), (0.0, drone(total_s, rate))]
    parts += [(flash_start_s + k * FLASH_PERIOD_S, hit) for k in range(3)]
    return mix(parts, total_s, rate)


def write_wav(path: str, samples: list[float], rate: int = RATE) -> None:
    """Mono 16-bit PCM WAV via the wave module: each sample clipped to [-1, 1]
    and stored as round(x * 32767)."""
    ints = [round(max(-1.0, min(1.0, x)) * 32767) for x in samples]
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(struct.pack(f"<{len(ints)}h", *ints))


def read_wav(path: str) -> tuple[list[float], int]:
    """Read a mono 16-bit WAV: (samples as x / 32767 floats, rate). Raises
    ValueError for any other format."""
    try:
        with wave.open(path, "rb") as f:
            if f.getnchannels() != 1 or f.getsampwidth() != 2:
                raise ValueError("need a mono 16-bit WAV")
            rate = f.getframerate()
            raw = f.readframes(f.getnframes())
    except (wave.Error, EOFError) as e:
        raise ValueError(f"not a readable WAV: {e}") from e
    ints = struct.unpack(f"<{len(raw) // 2}h", raw)
    return [v / 32767 for v in ints], rate


def synthesize_speech(
    text: str, out_path: str, voice: str = "Microsoft David Desktop", rate: int = -4
) -> None:
    """Windows only: run PowerShell with System.Speech.Synthesis.SpeechSynthesizer
    (voice, Rate = rate, -10..10, slow and flat) writing a WAV to out_path via
    SetOutputToWaveFile; text goes in through an environment variable or stdin,
    never pasted into the command line (the apostrophe in "I'm"). Raises OSError
    when PowerShell fails. Never run by tests."""
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoice($env:HAL_VOICE); "
        "$s.Rate = [int]$env:HAL_RATE; "
        "$s.SetOutputToWaveFile($env:HAL_OUT); "
        "$s.Speak($env:HAL_TEXT); "
        "$s.Dispose()"
    )
    env = dict(os.environ, HAL_TEXT=text, HAL_VOICE=voice, HAL_RATE=str(rate), HAL_OUT=out_path)
    done = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        env=env,
        capture_output=True,
        text=True,
    )
    if done.returncode != 0:
        raise OSError(f"PowerShell speech failed: {done.stderr.strip()}")


def main(argv: list[str] | None = None) -> int:
    """CLI: --out (default hal.wav beside this file). synthesize_speech(LINE) to a
    temp WAV, read_wav, pitch_down, reverb, build_track, write_wav; prints the
    output path and its duration. Returns 0, or 1 with a message when the speech
    step fails."""
    parser = argparse.ArgumentParser(description="Render hal.wav.")
    parser.add_argument("--out", default=str(Path(__file__).resolve().with_name("hal.wav")))
    parser.add_argument("--text", default=LINE, help="spoken line (default: the HAL line)")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        speech = str(Path(tmp) / "line.wav")
        try:
            synthesize_speech(args.text, speech)
            voice, rate = read_wav(speech)
        except (OSError, ValueError) as e:
            print(f"speech step failed: {e}", file=sys.stderr)
            return 1
    track = build_track(reverb(pitch_down(voice), rate), rate)
    write_wav(args.out, track, rate)
    print(f"{args.out}: {len(track) / rate:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
