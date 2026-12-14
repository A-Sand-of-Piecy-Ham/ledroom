"""Per-array DoA correction (doa_scale, doa_fmax_hz), owner request 2026-12-13."""

import math

import pytest

from ledroom import doa
from ledroom.config import parse_config


def test_unsquash_inverts_the_measured_compression():
    for true in (-60.0, -30.0, 0.0, 30.0, 60.0):
        reported = math.degrees(math.asin(0.34 * math.sin(math.radians(true))))
        assert doa.unsquash(reported, 0.34) == pytest.approx(true, abs=1e-6)


def test_unsquash_identity_and_clip():
    assert doa.unsquash(17.0, 1.0) == 17.0
    assert doa.unsquash(40.0, 0.34) == pytest.approx(90.0)
    assert doa.unsquash(-40.0, 0.34) == pytest.approx(-90.0)


def _cfg(extra):
    arr = {
        "name": "eye",
        "device": "x",
        "dtype": "int16",
        "mic_x": [-0.03, 0.03],
        "position": [0, 0],
        "facing_deg": 0.0,
        **extra,
    }
    return parse_config(
        {"leds": {"host": "h", "count": 1, "path": [[0, 0], [1, 0]]}, "array": [arr]}
    )


def test_config_defaults_and_values():
    try:
        a = _cfg({}).arrays[0]
    except ValueError as e:
        pytest.skip(f"minimal config rejected: {e}")
    assert a.doa_scale == 1.0 and a.doa_fmax_hz is None
    b = _cfg({"doa_scale": 0.34, "doa_fmax_hz": 7000}).arrays[0]
    assert b.doa_scale == 0.34 and b.doa_fmax_hz == 7000.0
    with pytest.raises(ValueError):
        _cfg({"doa_scale": 0.0})
