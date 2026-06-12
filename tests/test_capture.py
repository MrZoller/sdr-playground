"""Capture I/O round-trips and the synthetic source.

No hardware needed: these verify the .cf32/.npy on-disk format and the
synthetic tone generator that lets the rest of the kit be tested dongle-free.
"""

from __future__ import annotations

import numpy as np

from sdrkit import transforms
from sdrkit.capture import (
    CaptureMeta,
    load_cf32,
    load_npy,
    save_cf32,
    save_npy,
    synthetic_iq,
)


def _meta(n):
    return CaptureMeta(
        center_freq=100.3e6, sample_rate=2.048e6, gain="auto",
        num_samples=n, timestamp=0.0, note="test",
    )


def test_cf32_roundtrip(tmp_path):
    iq = (np.random.default_rng(0).standard_normal(2048)
          + 1j * np.random.default_rng(1).standard_normal(2048)).astype(np.complex64)
    path = str(tmp_path / "cap.cf32")
    save_cf32(path, iq, _meta(iq.size))
    loaded, meta = load_cf32(path)
    # complex64 is exact through the interleaved-float32 round trip.
    assert np.array_equal(loaded, iq)
    assert meta is not None
    assert meta.center_freq == 100.3e6
    assert meta.sample_rate == 2.048e6


def test_npy_roundtrip(tmp_path):
    iq = synthetic_iq(4096, tones_hz=(50e3,), seed=2)
    path = str(tmp_path / "cap.npy")
    save_npy(path, iq, _meta(iq.size))
    loaded, meta = load_npy(path)
    assert np.array_equal(loaded, iq)
    assert meta is not None and meta.note == "test"


def test_synthetic_tone_lands_in_right_bin():
    """A synthetic tone at +100 kHz should peak at +100 kHz in the spectrum."""
    fs = 2.048e6
    iq = synthetic_iq(1 << 16, sample_rate=fs, tones_hz=(100e3,), snr_db=40.0, seed=3)
    freqs, pdb = transforms.psd(iq, fs, window_name="hann")
    peak_hz = freqs[int(np.argmax(pdb))]
    # Bin spacing is fs/N ~ 31 Hz; allow a couple bins of slack.
    assert abs(peak_hz - 100e3) < 200.0


def test_synthetic_snr_is_in_the_ballpark():
    """Higher requested SNR should yield a higher measured peak/noise ratio."""
    from sdrkit.metrics import estimate_snr_db
    fs = 2.048e6
    hi = estimate_snr_db(synthetic_iq(1 << 14, sample_rate=fs, snr_db=40, seed=4))
    lo = estimate_snr_db(synthetic_iq(1 << 14, sample_rate=fs, snr_db=5, seed=5))
    assert hi > lo


def test_save_cf32_accepts_non_contiguous_input(tmp_path):
    """A strided slice (already complex64, so np.asarray won't copy) used to
    crash .view(float32); save must make it contiguous itself."""
    rng = np.random.default_rng(1)
    iq = (rng.standard_normal(64) + 1j * rng.standard_normal(64)).astype(np.complex64)
    path = str(tmp_path / "strided.cf32")
    save_cf32(path, iq[::2])
    back, _ = load_cf32(path)
    assert np.array_equal(back, iq[::2])
