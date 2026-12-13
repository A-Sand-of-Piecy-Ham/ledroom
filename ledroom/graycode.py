"""Temporal Gray-code LED identification (M18): every LED lit at once, decoded per pixel.

LED i shows the code g = gray(i + 1) (code 0 is all-off, which a camera cannot see, so
LED 0 gets code 1). For each bit b there is a pattern frame (LEDs whose bit b is 1 lit)
and its inverse. A pixel's bit is "pattern brighter than inverse"; its contrast is the
difference. Adjacent LEDs differ in one bit, so a pixel between two of them decodes to
one of the two, which is fine: the centroid of each index is a contrast-weighted mean.

Pure numpy, no hardware: `calib.capture_graycode` shows the frames and grabs the images.
"""

from __future__ import annotations

import numpy as np

MIN_CONTRAST = 15.0  # gray levels a pixel must differ between a pattern and its inverse
MIN_PIXELS = 3  # fewest pixels behind a centroid


def gray(n: np.ndarray | int) -> np.ndarray | int:
    """Binary reflected Gray code of n (works on ints and integer arrays)."""
    return n ^ (n >> 1)


def from_gray(g: np.ndarray | int) -> np.ndarray | int:
    """Inverse of gray: the binary number whose Gray code is g."""
    n = g
    for shift in (1, 2, 4, 8, 16, 32):  # prefix XOR of the bits, high to low
        n = n ^ (n >> shift)
    return n


def bit_count(count: int) -> int:
    """Bits needed for codes 1..count."""
    return max(1, int(count).bit_length())


def gray_masks(count: int) -> np.ndarray:
    """(B, count) bool: row b says which LEDs are lit in pattern b (bit b of gray(i + 1)).

    The inverse frame of row b is its complement. Every LED is lit in at least one
    pattern, because its code is nonzero.
    """
    codes = gray(np.arange(1, count + 1))
    return np.stack([(codes >> b) & 1 for b in range(bit_count(count))]).astype(bool)


def decode_gray(
    pattern_frames,
    inverse_frames,
    count: int,
    min_contrast: float = MIN_CONTRAST,
    min_pixels: int = MIN_PIXELS,
) -> np.ndarray:
    """(count, 2) pixel centroids (u, v) of each LED, NaN for unseen ones.

    pattern_frames / inverse_frames: B images each, bit 0 first, (H, W) or (H, W, 3)
    (color is averaged to gray). Per pixel and bit: bit = pattern > inverse, contrast =
    |pattern - inverse|. A pixel is valid when its smallest contrast over all bits is
    at least min_contrast. Code -> Gray-to-binary -> index = code - 1; indices outside
    0..count-1 are dropped. An LED's centroid is the contrast-weighted mean position of
    its pixels, kept when there are at least min_pixels of them.
    """
    nbits = bit_count(count)
    if len(pattern_frames) != nbits or len(inverse_frames) != nbits:
        raise ValueError(f"need {nbits} pattern and inverse frames for {count} LEDs")

    def gray_img(f):
        a = np.asarray(f, dtype=np.float64)
        return a.mean(axis=2) if a.ndim == 3 else a

    p = np.stack([gray_img(f) for f in pattern_frames])
    n = np.stack([gray_img(f) for f in inverse_frames])
    diff = p - n
    contrast = np.abs(diff)
    valid = contrast.min(axis=0) >= min_contrast
    g = np.zeros(valid.shape, dtype=np.int64)
    for b in range(nbits):
        g |= (diff[b] > 0).astype(np.int64) << b
    index = from_gray(g) - 1
    valid &= (index >= 0) & (index < count)
    ys, xs = np.nonzero(valid)
    ids = index[ys, xs]
    w = contrast.mean(axis=0)[ys, xs]
    npx = np.bincount(ids, minlength=count)
    sw = np.bincount(ids, weights=w, minlength=count)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.bincount(ids, weights=w * xs, minlength=count) / sw
        v = np.bincount(ids, weights=w * ys, minlength=count) / sw
    uv = np.stack([u, v], axis=1)
    uv[npx < min_pixels] = np.nan
    return uv


def pose_shift(rvec_a, tvec_a, rvec_b, tvec_b) -> tuple[float, float]:
    """(metres, degrees) the camera moved between two OpenCV room->camera poses.

    Metres between the camera centres, degrees of the relative rotation.
    """

    def rot(r):
        r = np.asarray(r, float).reshape(3)
        th = np.linalg.norm(r)
        if th < 1e-12:
            return np.eye(3)
        k = r / th
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * (kx @ kx)

    ra, rb = rot(rvec_a), rot(rvec_b)
    ca = -ra.T @ np.asarray(tvec_a, float).reshape(3)
    cb = -rb.T @ np.asarray(tvec_b, float).reshape(3)
    cos = (np.trace(ra @ rb.T) - 1.0) / 2.0
    return float(np.linalg.norm(ca - cb)), float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
