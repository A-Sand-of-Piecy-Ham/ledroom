"""Sound-event classifier (CS 441 part; lowest priority). Stubs for M9.

numpy only: log-mel features, clip embedding = per-mel mean and std, softmax
regression trained by gradient descent. Data layout: <root>/<label>/*.wav.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def mel_filterbank(rate: int, n_fft: int, n_mels: int = 40, fmin: float = 50.0) -> np.ndarray:
    """(n_mels, n_fft//2 + 1) triangular filters on the HTK mel scale, fmin..rate/2.

    Each filter peaks at 1. Rows are non-negative and every row has a non-zero entry.
    """
    raise NotImplementedError("M9: mel_filterbank")


def logmel(
    x: np.ndarray, rate: int, n_fft: int = 512, hop: int = 256, n_mels: int = 40
) -> np.ndarray:
    """(frames, n_mels) log(mel power + 1e-10) of mono x, Hann frames of n_fft every hop."""
    raise NotImplementedError("M9: logmel")


def embed(x: np.ndarray, rate: int) -> np.ndarray:
    """(2 * n_mels,) clip embedding: per-mel mean then per-mel std of logmel(x)."""
    raise NotImplementedError("M9: embed")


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
        raise NotImplementedError("M9: Model.predict_proba")

    def predict(self, X: np.ndarray) -> list[str]:
        raise NotImplementedError("M9: Model.predict")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("M9: Model.save")

    @classmethod
    def load(cls, path: str | Path) -> Model:
        raise NotImplementedError("M9: Model.load")


def train(
    X: np.ndarray, y: list[str], epochs: int = 300, lr: float = 0.1, l2: float = 1e-3, seed: int = 0
) -> Model:
    """Fit softmax regression. Deterministic for a given seed."""
    raise NotImplementedError("M9: train")


def cli_main(argv: list[str]) -> int:
    """`ledroom classify ...`.

    train DATA_DIR MODEL.npz: hold out 20% of each class (seeded), train on the rest,
        print held-out per-class accuracy, then fit on all data and save MODEL.npz.
    predict MODEL.npz FILE.wav...: print one line per file, `<file> <label> <p>`.
    Returns the exit status (2 for bad usage).
    """
    raise NotImplementedError("M9: cli_main")


def load_dataset(root: str | Path, rate: int = 16000) -> tuple[np.ndarray, list[str]]:
    """Embeddings and labels from <root>/<label>/*.wav (channel 0 of each file)."""
    raise NotImplementedError("M9: load_dataset")
