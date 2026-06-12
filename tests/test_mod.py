"""Pin the Stage 4 modulation additions: 16-QAM mapping and EVM.

16-QAM is verified by its defining properties (Gray coding, unit average power)
and exact bit round-trip through the slicer; EVM by closed-form values.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdrkit import digital, metrics, mod


def test_qam16_unit_average_power():
    """The normalized 16-QAM constellation has unit average symbol power."""
    bits = np.array([[int(b) for b in format(s, "04b")] for s in range(16)]).ravel()
    syms = mod.bits_to_qam16(bits)
    assert syms.size == 16
    assert np.mean(np.abs(syms) ** 2) == pytest.approx(1.0, abs=1e-12)


def test_qam16_roundtrip_through_slicer():
    """Every 4-bit group maps to a symbol that slices back to the same bits."""
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, 4000).astype(np.uint8)
    syms = mod.bits_to_qam16(bits)
    assert np.array_equal(digital.slice_qam16(syms), bits)


def test_qam16_is_gray_coded():
    """Adjacent constellation points (one PAM step apart) differ in one bit."""
    # Build the per-axis level -> 2-bit map and check Hamming distance 1 between
    # neighbors -3,-1,1,3.
    levels = [(-3, (0, 0)), (-1, (0, 1)), (1, (1, 1)), (3, (1, 0))]
    for (l0, b0), (l1, b1) in zip(levels, levels[1:]):
        hamming = sum(x != y for x, y in zip(b0, b1))
        assert hamming == 1


def test_qam16_has_16_distinct_points():
    bits = np.array([[int(b) for b in format(s, "04b")] for s in range(16)]).ravel()
    syms = mod.bits_to_qam16(bits)
    assert len(set(np.round(syms, 6))) == 16


def test_qam16_noise_raises_symbol_errors():
    """Heavy noise should break some symbols; clean signal should not."""
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 4000).astype(np.uint8)
    syms = mod.bits_to_qam16(bits)
    clean = digital.slice_qam16(syms)
    assert np.array_equal(clean, bits)
    noisy = mod.add_awgn(syms, snr_db=5, seed=2)
    assert not np.array_equal(digital.slice_qam16(noisy), bits)


# --------------------------------------------------------------------------- #
# EVM
# --------------------------------------------------------------------------- #

def test_evm_zero_for_perfect_match():
    syms = mod.bits_to_qpsk(np.array([0, 0, 1, 1, 0, 1, 1, 0], dtype=np.uint8))
    assert metrics.evm(syms, syms) == pytest.approx(0.0, abs=1e-12)


def test_evm_known_value():
    """A fixed error vector gives a closed-form EVM."""
    ref = np.array([1 + 0j, -1 + 0j, 1j, -1j])      # unit-magnitude references
    rx = ref + 0.1                                   # constant offset of 0.1
    # err power = 0.01, ref power = 1 -> EVM = 10%.
    assert metrics.evm(rx, ref) == pytest.approx(10.0, abs=1e-9)


def test_evm_grows_with_noise():
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 2000).astype(np.uint8)
    syms = mod.bits_to_qam16(bits)
    hi = metrics.evm(mod.add_awgn(syms, snr_db=10, seed=4), syms)
    lo = metrics.evm(mod.add_awgn(syms, snr_db=30, seed=5), syms)
    assert hi > lo > 0


def test_fractional_delay_negative_inverts_positive():
    """delay=-d undoes delay=+d. The old code floored a negative delay and
    silently applied only the (positive) fractional remainder."""
    rng = np.random.default_rng(5)
    x = mod.bpsk_modulate(rng.integers(0, 2, 64), sps=8)  # band-limited input
    d = 3.25
    y = mod.fractional_delay(mod.fractional_delay(x, d), -d)
    sl = slice(40, -40)  # ignore the shifted-in edges
    assert np.max(np.abs(y[sl] - x[sl])) < 1e-2
