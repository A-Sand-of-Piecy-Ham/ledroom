"""Offline music-mode render: wav -> the strip over time, beside a mel spectrogram.

usage: uv run --with matplotlib --with soundfile python render_music.py \
    IN.wav OUT.png [start_s dur_s] [key=value ...]
key=value overrides NoiseGate kwargs (e.g. cross_band_db=12 release_s=0.3).
Feeds the same path App.step uses: latest `block` samples every 1/fps s,
band_levels -> NoiseGate -> effects.spectrum_smooth.
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

from ledroom import effects, features
from ledroom.config import AudioConfig

wav, out = sys.argv[1], sys.argv[2]
rest = sys.argv[3:]
nums = [a for a in rest if "=" not in a]
kw = {k: float(v) for k, v in (a.split("=") for a in rest if "=" in a)}
gamma = kw.pop("gamma", AudioConfig().music_gamma)
rel = kw.pop("rel_db", 0.0)
start, dur = (float(nums[0]), float(nums[1])) if nums else (0.0, 30.0)

a = AudioConfig(band_edges_hz=[80, 200, 400, 800, 1600, 3200, 5600, 7900])
x, rate = sf.read(wav)
assert rate == a.rate
x = x[int(start * rate) : int((start + dur) * rate)] * 0.5
edges = a.music_edges()
gk = dict(
    margin_db=a.gate_margin_db,
    min_span_db=a.gate_min_span_db,
    bg_rise_db_per_s=a.gate_bg_rise_db_per_s,
    flat_threshold=a.gate_flat_threshold,
    flat_ramp=a.gate_flat_ramp,
    attack_s=a.gate_attack_s,
    release_s=a.gate_release_s,
    bg_smooth_s=a.gate_bg_smooth_s,
    cross_band_db=a.gate_cross_band_db,
    range_db=a.gate_range_db,
)
gk.update(kw)
gate = features.NoiseGate(len(edges) - 1, rate, edges, **gk)
fps, n = 40, a.block
hop = rate // fps
frames, spec = [], []
x = np.concatenate([np.zeros(n), x])
for end in range(n, len(x), hop):
    blk = x[end - n : end] + 1e-4 * np.random.standard_normal(n)
    db = features.band_levels(blk, rate, edges)
    lv = gate.update(blk, db, 1 / fps)
    if rel:
        lv = lv * np.clip((db - np.max(db) + rel) / rel, 0, 1)
    lv = lv**gamma
    frames.append(effects.spectrum_smooth(lv, 300))
    spec.append(db)
img = np.stack(frames)
spec = np.array(spec)
lv_all = img.max(axis=2) / 255.0
flicker = np.abs(np.diff(lv_all, axis=0)).mean()
print(
    f"frames {len(img)}  mean lit {lv_all.mean():.2f}  "
    f"frac LEDs >0.5 {np.mean(lv_all > 0.5):.2f}  flicker (mean |dV|/frame) {flicker:.3f}"
)
fig, ax = plt.subplots(1, 2, figsize=(12, 8), sharey=True)
ax[0].imshow(
    spec,
    aspect="auto",
    cmap="magma",
    vmin=spec.max() - 60,
    vmax=spec.max(),
    extent=[0, spec.shape[1], dur, 0],
)
ax[0].set_title("band levels dB (input)")
ax[0].set_xlabel("band")
ax[0].set_ylabel("s")
ax[1].imshow(img, aspect="auto", extent=[0, 300, dur, 0])
ax[1].set_title(
    f"strip: {gk['range_db']:g} dB range, brightness = level^{gamma:g}  "
    f"({start:g}-{start + dur:g} s)"
)
ax[1].set_xlabel("LED")
fig.tight_layout()
fig.savefig(out, dpi=70)
