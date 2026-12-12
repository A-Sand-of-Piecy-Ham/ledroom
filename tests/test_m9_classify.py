"""M9: the sound classifier, on synthetic tone / noise / click clips."""

import wave

import numpy as np
import pytest

from ledroom import classify
from ledroom.classify import Model, embed, load_dataset, logmel, mel_filterbank, train

RATE = 16000
LABELS = ["click", "noise", "tone"]


def clip(label: str, seed: int, seconds: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    if label == "tone":
        f = rng.uniform(300, 3000)
        return rng.uniform(0.2, 0.6) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    if label == "noise":
        return rng.uniform(0.05, 0.4) * rng.standard_normal(n)
    x = 1e-3 * rng.standard_normal(n)  # click: a few sharp impulses on low noise
    for k in rng.choice(n - 64, size=rng.integers(3, 8), replace=False):
        x[k : k + 8] += rng.uniform(0.5, 0.9) * rng.standard_normal(8)
    return x


def dataset(per_class: int, offset: int = 0):
    xs, ys = [], []
    for i, lab in enumerate(LABELS):
        for k in range(per_class):
            xs.append(embed(clip(lab, offset + 100 * i + k), RATE))
            ys.append(lab)
    return np.array(xs), ys


def write_dataset(root, per_class: int, offset: int = 0):
    for i, lab in enumerate(LABELS):
        (root / lab).mkdir(parents=True)
        for k in range(per_class):
            x = np.round(clip(lab, offset + 100 * i + k) * 32767).astype("<i2")
            with wave.open(str(root / lab / f"{k:02d}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(x.tobytes())


# --- features -------------------------------------------------------------------------


def test_mel_filterbank_shape_and_values():
    fb = mel_filterbank(RATE, 512, 40)
    assert fb.shape == (40, 257)
    assert (fb >= 0).all() and (fb <= 1 + 1e-9).all()
    assert (fb.max(axis=1) > 0).all()  # every filter catches at least one bin
    assert (fb[10:].max(axis=1) > 0.8).all()  # the wider ones peak near 1 (bins are discrete)
    peaks = fb.argmax(axis=1)
    assert (np.diff(peaks) >= 0).all()  # filters are ordered by frequency
    assert fb[:, 0].sum() == 0  # nothing below fmin = 50 Hz at DC


def test_mel_filterbank_other_sizes():
    assert mel_filterbank(8000, 256, 20).shape == (20, 129)


def test_logmel_shape_and_finiteness():
    x = clip("noise", 0)
    m = logmel(x, RATE)
    assert m.ndim == 2 and m.shape[1] == 40 and 55 <= m.shape[0] <= 65
    assert np.isfinite(m).all()
    assert np.isfinite(logmel(np.zeros(4000), RATE)).all()  # the 1e-10 floor, no -inf


def test_logmel_tracks_the_tone_frequency():
    lo = logmel(np.sin(2 * np.pi * 500 * np.arange(8000) / RATE), RATE).mean(axis=0)
    hi = logmel(np.sin(2 * np.pi * 3000 * np.arange(8000) / RATE), RATE).mean(axis=0)
    assert lo.argmax() < hi.argmax()


def test_embed_is_mean_then_std_of_logmel():
    x = clip("tone", 3)
    e = embed(x, RATE)
    m = logmel(x, RATE)
    assert e.shape == (80,) and np.isfinite(e).all()
    assert np.allclose(e[:40], m.mean(axis=0)) and np.allclose(e[40:], m.std(axis=0))


# --- model ----------------------------------------------------------------------------


def test_train_and_predict_on_held_out_clips():
    X, y = dataset(20)
    Xt, yt = dataset(10, offset=5000)
    model = train(X, y)
    assert sorted(model.labels) == LABELS
    pred = model.predict(Xt)
    assert isinstance(pred, list) and len(pred) == len(yt)
    acc = np.mean([p == t for p, t in zip(pred, yt, strict=False)])
    assert acc >= 0.9


def test_predict_proba_is_a_distribution():
    X, y = dataset(10)
    model = train(X, y)
    p = model.predict_proba(X)
    assert p.shape == (len(y), 3) and (p >= 0).all()
    assert np.allclose(p.sum(axis=1), 1.0)
    assert [model.labels[i] for i in p.argmax(axis=1)] == model.predict(X)


def test_training_is_deterministic_and_seeded():
    X, y = dataset(8)
    a, b = train(X, y, seed=1), train(X, y, seed=1)
    assert np.array_equal(a.W, b.W) and np.array_equal(a.b, b.b)


def test_save_and_load_round_trip(tmp_path):
    X, y = dataset(10)
    model = train(X, y)
    model.save(tmp_path / "m.npz")
    again = Model.load(tmp_path / "m.npz")
    assert again.labels == model.labels
    assert np.allclose(again.predict_proba(X), model.predict_proba(X), atol=1e-12)
    assert again.predict(X) == model.predict(X)


# --- data and CLI ---------------------------------------------------------------------


def test_load_dataset_reads_one_folder_per_label(tmp_path):
    write_dataset(tmp_path, 4)
    X, y = load_dataset(tmp_path)
    assert X.shape == (12, 80) and sorted(set(y)) == LABELS and y.count("tone") == 4
    assert np.isfinite(X).all()


def test_cli_train_reports_per_class_accuracy_and_saves(tmp_path, capsys):
    write_dataset(tmp_path / "data", 12)
    out = tmp_path / "model.npz"
    assert classify.cli_main(["train", str(tmp_path / "data"), str(out)]) == 0
    text = capsys.readouterr().out
    assert out.is_file()
    for lab in LABELS:
        assert lab in text  # one accuracy line per class
    assert Model.load(out).labels == sorted(LABELS) or set(Model.load(out).labels) == set(LABELS)


def test_cli_predict_prints_file_label_probability(tmp_path, capsys):
    write_dataset(tmp_path / "data", 12)
    out = tmp_path / "model.npz"
    classify.cli_main(["train", str(tmp_path / "data"), str(out)])
    capsys.readouterr()
    test_root = tmp_path / "test"
    write_dataset(test_root, 2, offset=7000)
    files = sorted(test_root.glob("*/*.wav"))
    assert classify.cli_main(["predict", str(out), *map(str, files)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == len(files)
    right = 0
    for f, line in zip(files, lines, strict=False):
        name, label, p = line.split()
        assert name == str(f) and 0.0 <= float(p) <= 1.0
        right += label == f.parent.name
    assert right >= 0.8 * len(files)


@pytest.mark.parametrize("argv", [[], ["frobnicate"], ["train"], ["predict"]])
def test_cli_bad_usage_returns_2(argv, capsys):
    assert classify.cli_main(argv) == 2
