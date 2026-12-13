#!/usr/bin/env python3
"""Paper figure: Kinect v1 depth noise at a flat wall against distance.

    uv run --with matplotlib docs/paper/fig_depth_noise.py

Reads docs/paper/data/depth_noise.csv (a copy of config/depth_noise.csv from the Pi, written by
scripts/depth-noise) and writes fig-depth-noise.png beside this file. Plots, per recording:
temporal sigma (per-pixel std over 100 frames, median over pixels) and spatial RMS about a
fitted plane. Two rows at about 2.2 m have a spatial RMS over 400 mm: a failed plane fit, not
sensor noise (the same distance gave 12 mm minutes later), so rows over SPATIAL_OUTLIER_MM are
dropped and the count is printed in the caption. Curves: the survey's assumed sigma
10 + 3 d^2 mm, and the sigma the 2026-12-13 survey solve fitted from its own depth residuals,
2.5 + 3.39 d^2 mm, which is an upper bound because it includes solver error.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SPATIAL_OUTLIER_MM = 100.0  # a plane-fit failure, not noise; see the docstring
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 of the validated palette
INK, INK2 = "#191919", "#666666"

rows = list(csv.DictReader(open(HERE / "data" / "depth_noise.csv")))
kept = [r for r in rows if float(r["spatial_rms_mm"]) < SPATIAL_OUTLIER_MM]
d = np.array([float(r["distance_m"]) for r in kept])
temporal = np.array([float(r["temporal_sigma_mm"]) for r in kept])
spatial = np.array([float(r["spatial_rms_mm"]) for r in kept])

fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=200)
grid = np.linspace(0.8, 3.2, 100)
ax.plot(grid, 10 + 3 * grid**2, color=INK2, lw=2, ls="--")
ax.plot(grid, 2.5 + 3.39 * grid**2, color=INK2, lw=2, ls=":")
ax.scatter(d, spatial, s=40, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
ax.scatter(d, temporal, s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)

# Direct labels instead of a legend: four items, each placed by its own data.
ax.annotate(
    "spatial RMS about a plane",
    (d.max(), spatial.max()),
    xytext=(8, 4),
    textcoords="offset points",
    color=INK,
    fontsize=8,
)
ax.annotate(
    "temporal σ (per pixel, 100 frames)",
    (d.max(), temporal.max()),
    xytext=(8, -12),
    textcoords="offset points",
    color=INK,
    fontsize=8,
)
# Curve labels sit past the curves' right ends, so they cannot collide with them.
ax.text(3.24, 10 + 3 * 3.2**2, "assumed\n10 + 3d²", color=INK2, fontsize=8, va="center")
ax.text(
    3.24,
    2.5 + 3.39 * 3.2**2 - 3,
    "survey fit\n2.5 + 3.39d²\n(upper bound)",
    color=INK2,
    fontsize=8,
    va="center",
)

ax.set_xlabel("distance to wall (m)", color=INK)
ax.set_ylabel("depth error (mm)", color=INK)
ax.set_xlim(0.8, 3.2)
ax.set_ylim(0, 45)
ax.grid(color="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color("#bbbbbb")
ax.tick_params(colors=INK2)
dropped = len(rows) - len(kept)
ax.set_title(
    f"Kinect v1 depth noise at a flat wall ({len(kept)} recordings; "
    f"{dropped} plane-fit failures dropped)",
    fontsize=9,
    color=INK,
)
fig.tight_layout()
fig.savefig(HERE / "fig-depth-noise.png")
print(f"wrote {HERE / 'fig-depth-noise.png'}: {len(kept)} kept, {dropped} dropped")
