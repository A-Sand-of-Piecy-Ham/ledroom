"""Sound-event classifier (CS 441 part; lowest priority).

numpy only: log-mel features, clip embedding = per-mel mean and std, softmax
regression trained by gradient descent. Data layout: <root>/<label>/*.wav.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .capture import read_wav

_USAGE = "usage: ledroom classify train DATA_DIR MODEL.npz | predict MODEL.npz FILE.wav..."
_MODEL_RATE = 16000
_HOLDOUT = 0.2
_SEED = 0


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=float) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=float) / 2595.0) - 1.0)


def mel_filterbank(rate: int, n_fft: int, n_mels: int = 40, fmin: float = 50.0) -> np.ndarray:
    """(n_mels, n_fft//2 + 1) triangular filters on the HTK mel scale, fmin..rate/2.

    Each filter peaks at 1. Rows are non-negative and every row has a non-zero entry.
    """
    freqs = np.arange(n_fft // 2 + 1) * rate / n_fft
    edges = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(rate / 2), n_mels + 2))
    fb = np.zeros((n_mels, freqs.size))
    for i in range(n_mels):
        lo, mid, hi = edges[i : i + 3]
        up = (freqs - lo) / (mid - lo)
        down = (hi - freqs) / (hi - mid)
        fb[i] = np.clip(np.minimum(up, down), 0.0, 1.0)
        if fb[i].max() <= 0:  # narrower than a bin: give it the nearest bin
            fb[i, int(np.argmin(np.abs(freqs - mid)))] = 1.0
    return fb


def logmel(
    x: np.ndarray, rate: int, n_fft: int = 512, hop: int = 256, n_mels: int = 40
) -> np.ndarray:
    """(frames, n_mels) log(mel power + 1e-10) of mono x, Hann frames of n_fft every hop."""
    x = np.asarray(x, dtype=float)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    n_frames = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.log(power @ mel_filterbank(rate, n_fft, n_mels).T + 1e-10)


def embed(x: np.ndarray, rate: int) -> np.ndarray:
    """(2 * n_mels,) clip embedding: per-mel mean then per-mel std of logmel(x)."""
    m = logmel(x, rate)
    return np.concatenate([m.mean(axis=0), m.std(axis=0)])


@dataclass
class Model:
    """Softmax regression over standardised embeddings."""

    labels: list[str]
    mean: np.ndarray
    std: np.ndarray
    W: np.ndarray
    b: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """(n, len(labels)) class probabilities; rows sum to 1."""
        return _softmax(((np.atleast_2d(X) - self.mean) / self.std) @ self.W + self.b)

    def predict(self, X: np.ndarray) -> list[str]:
        return [self.labels[i] for i in self.predict_proba(X).argmax(axis=1)]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:  # a file object, so numpy adds no suffix
            np.savez(
                f,
                labels=np.array(self.labels),
                mean=self.mean,
                std=self.std,
                W=self.W,
                b=self.b,
            )

    @classmethod
    def load(cls, path: str | Path) -> Model:
        with np.load(path) as z:
            return cls([str(s) for s in z["labels"]], z["mean"], z["std"], z["W"], z["b"])


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def train(
    X: np.ndarray, y: list[str], epochs: int = 300, lr: float = 0.1, l2: float = 1e-3, seed: int = 0
) -> Model:
    """Fit softmax regression. Deterministic for a given seed."""
    X = np.asarray(X, dtype=float)
    labels = sorted(set(y))
    t = np.array([labels.index(s) for s in y])
    onehot = np.eye(len(labels))[t]
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Z = (X - mean) / std
    rng = np.random.default_rng(seed)
    W = 0.01 * rng.standard_normal((X.shape[1], len(labels)))
    b = np.zeros(len(labels))
    for _ in range(epochs):
        err = (_softmax(Z @ W + b) - onehot) / len(Z)
        W -= lr * (Z.T @ err + l2 * W)
        b -= lr * err.sum(axis=0)
    return Model(labels, mean, std, W, b)


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Linear-interpolation resample; adequate for a classifier's coarse features."""
    if src == dst or x.size == 0:
        return x
    n = max(1, round(x.size * dst / src))
    return np.interp(np.arange(n) * src / dst, np.arange(x.size), x)


def _clip_embedding(path: str | Path, rate: int) -> np.ndarray:
    samples, file_rate = read_wav(path)
    return embed(_resample(samples[:, 0].astype(float), file_rate, rate), rate)


def load_dataset(root: str | Path, rate: int = 16000) -> tuple[np.ndarray, list[str]]:
    """Embeddings and labels from <root>/<label>/*.wav (channel 0 of each file)."""
    xs: list[np.ndarray] = []
    ys: list[str] = []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for f in sorted(folder.glob("*.wav")):
            xs.append(_clip_embedding(f, rate))
            ys.append(folder.name)
    if not xs:
        raise ValueError(f"{root}: no <label>/*.wav files found")
    return np.array(xs), ys


def _split(y: list[str], seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train and held-out indices: round(20%) of each class, at least 1, none if n < 2."""
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for lab in sorted(set(y)):
        idx = rng.permutation([i for i, s in enumerate(y) if s == lab])
        k = max(1, round(_HOLDOUT * idx.size)) if idx.size >= 2 else 0
        test_idx += idx[:k].tolist()
        train_idx += idx[k:].tolist()
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


def _cli_train(data_dir: str, out: str) -> int:
    X, y = load_dataset(data_dir)
    tr, te = _split(y, _SEED)
    held = train(X[tr], [y[i] for i in tr], seed=_SEED)
    pred = held.predict(X[te]) if te.size else []
    truth = [y[i] for i in te]
    print("held-out accuracy per class:")
    for lab in sorted(set(y)):
        hits = [p == t for p, t in zip(pred, truth, strict=True) if t == lab]
        if hits:
            print(f"  {lab}: {np.mean(hits):.2f} ({sum(hits)}/{len(hits)})")
        else:
            print(f"  {lab}: no held-out clips")
    train(X, y, seed=_SEED).save(out)
    print(f"saved {out} ({len(y)} clips, {len(set(y))} classes)")
    return 0


def _cli_predict(model_path: str, files: list[str]) -> int:
    model = Model.load(model_path)
    for f in files:
        p = model.predict_proba(_clip_embedding(f, _MODEL_RATE)[None, :])[0]
        i = int(p.argmax())
        print(f"{f} {model.labels[i]} {p[i]:.3f}")
    return 0


def cli_main(argv: list[str]) -> int:
    """`ledroom classify ...`.

    train DATA_DIR MODEL.npz: hold out 20% of each class (seeded), train on the rest,
        print held-out per-class accuracy, then fit on all data and save MODEL.npz.
    predict MODEL.npz FILE.wav...: print one line per file, `<file> <label> <p>`.
    Returns the exit status (2 for bad usage).
    """
    if len(argv) == 3 and argv[0] == "train":
        run = lambda: _cli_train(argv[1], argv[2])  # noqa: E731
    elif len(argv) >= 3 and argv[0] == "predict":
        run = lambda: _cli_predict(argv[1], argv[2:])  # noqa: E731
    else:
        print(_USAGE, file=sys.stderr)
        return 2
    try:
        return run()
    except (OSError, ValueError, KeyError, EOFError) as e:
        print(f"classify: {e}", file=sys.stderr)
        return 1
