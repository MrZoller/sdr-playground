"""Pin the Stage 3 digital DSP by round-trip: modulate known bits, distort the
signal (ISI/timing/carrier offset/noise), recover, and check the bits return.

The references here are the no-impairment exact round-trip (matched filter) and
symbol-error-rate -> 0 at high SNR through the timing/carrier loops. Sync
ambiguities (integer symbol delay, M-fold phase rotation) are factored out by
``metrics.align_symbols`` so it's the *recovery* under test, not phase guessing.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdrkit import digital, metrics, mod

RNG = np.random.default_rng(12345)


# --------------------------------------------------------------------------- #
# Root-raised-cosine matched filter
# --------------------------------------------------------------------------- #

def test_rrc_is_symmetric_and_unit_energy():
    h = digital.rrc_taps(beta=0.35, sps=8, span_syms=8)
    assert np.allclose(h, h[::-1], atol=1e-12)        # linear phase
    assert abs(np.sum(h ** 2) - 1.0) < 1e-12          # unit energy


def test_rrc_cascade_is_isi_free():
    """RRC * RRC == raised cosine: ~zero at nonzero symbol instants (Nyquist)."""
    sps = 8
    h = digital.rrc_taps(beta=0.35, sps=sps, span_syms=10)
    rc = np.convolve(h, h)
    center = (rc.size - 1) // 2
    # Sample the cascade at integer symbol offsets away from the peak.
    for k in (1, 2, 3):
        assert abs(rc[center + k * sps]) < 0.02
    assert abs(rc[center] - 1.0) < 1e-6  # unit peak (autocorrelation at lag 0)


@pytest.mark.parametrize("modulate,slicer,bits_per_sym", [
    (mod.bpsk_modulate, digital.slice_bpsk, 1),
    (mod.qpsk_modulate, digital.slice_qpsk, 2),
])
def test_matched_filter_roundtrip_exact(modulate, slicer, bits_per_sym):
    """No channel impairment: pulse-shape -> matched filter -> recover bits exactly."""
    sps, beta, span = 8, 0.35, 8
    nbits = 200 * bits_per_sym
    bits = RNG.integers(0, 2, nbits).astype(np.uint8)
    taps = digital.rrc_taps(beta, sps, span)

    tx = modulate(bits, sps=sps, beta=beta, span_syms=span)
    rx = digital.matched_filter(tx, taps)

    # Combined filter delay is (len(taps)-1); symbols sit every sps samples.
    delay = taps.size - 1
    nsym = nbits // bits_per_sym
    sampled = rx[delay:delay + nsym * sps:sps]
    assert metrics.bit_error_rate(slicer(sampled), bits) == 0.0


# --------------------------------------------------------------------------- #
# Carrier recovery -- Costas loop
# --------------------------------------------------------------------------- #

def test_costas_corrects_bpsk_frequency_offset():
    bits = RNG.integers(0, 2, 4000).astype(np.uint8)
    syms = mod.bits_to_bpsk(bits)
    rxsig = mod.apply_cfo(syms, cfo_cycles_per_sample=0.005, phase0=0.7)
    rxsig = mod.add_awgn(rxsig, snr_db=20)
    out, _ = digital.costas_loop(rxsig, order=2, loop_bw=0.02)
    # Discard loop settling, then align (resolves +/- ambiguity).
    _, _, ser = metrics.align_symbols(out[500:], syms[500:], max_lag=4)
    assert ser < 0.01


def test_costas_corrects_qpsk_frequency_offset():
    bits = RNG.integers(0, 2, 8000).astype(np.uint8)
    syms = mod.bits_to_qpsk(bits)
    rxsig = mod.apply_cfo(syms, cfo_cycles_per_sample=0.003, phase0=0.3)
    rxsig = mod.add_awgn(rxsig, snr_db=25)
    out, _ = digital.costas_loop(rxsig, order=4, loop_bw=0.01)
    _, _, ser = metrics.align_symbols(out[800:], syms[800:], max_lag=4)
    assert ser < 0.01


def test_costas_rejects_bad_order():
    with pytest.raises(ValueError):
        digital.costas_loop(np.ones(10, dtype=complex), order=3)


# --------------------------------------------------------------------------- #
# Timing recovery
# --------------------------------------------------------------------------- #

def test_gardner_recovers_bpsk_with_timing_offset():
    sps, beta, span = 8, 0.35, 8
    bits = RNG.integers(0, 2, 500).astype(np.uint8)
    taps = digital.rrc_taps(beta, sps, span)
    tx = mod.bpsk_modulate(bits, sps=sps, beta=beta, span_syms=span)
    tx = mod.fractional_delay(tx, 3.4)            # non-integer timing offset
    rx = digital.matched_filter(tx, taps)
    rx = mod.add_awgn(rx, snr_db=25)
    syms = digital.gardner_recovery(rx, sps=sps, loop_bw=0.04)
    tx_syms = mod.bits_to_bpsk(bits)
    _, _, ser = metrics.align_symbols(syms, tx_syms, max_lag=40, settle=80)
    assert ser < 0.02


def test_mueller_muller_recovers_qpsk_with_timing_offset():
    sps, beta, span = 8, 0.35, 8
    bits = RNG.integers(0, 2, 1000).astype(np.uint8)
    taps = digital.rrc_taps(beta, sps, span)
    tx = mod.qpsk_modulate(bits, sps=sps, beta=beta, span_syms=span)
    tx = mod.fractional_delay(tx, 2.7)
    rx = digital.matched_filter(tx, taps)
    rx = mod.add_awgn(rx, snr_db=30)
    syms = digital.mueller_muller_recovery(rx, sps=sps, loop_bw=0.03)
    tx_syms = mod.bits_to_qpsk(bits)
    _, _, ser = metrics.align_symbols(syms, tx_syms, max_lag=40, settle=80)
    assert ser < 0.02


# --------------------------------------------------------------------------- #
# Slicers
# --------------------------------------------------------------------------- #

def test_slice_bpsk_roundtrip():
    bits = np.array([1, 0, 1, 1, 0, 0], dtype=np.uint8)
    assert np.array_equal(digital.slice_bpsk(mod.bits_to_bpsk(bits)), bits)


def test_slice_qpsk_roundtrip():
    bits = np.array([1, 0, 0, 1, 1, 1, 0, 0], dtype=np.uint8)
    assert np.array_equal(digital.slice_qpsk(mod.bits_to_qpsk(bits)), bits)
