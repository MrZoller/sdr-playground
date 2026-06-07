"""Signal-quality and verification helpers.

This module grows over the milestones (EVM in Stage 4, NCD in Stage 6). For
Stage 0/1 it carries the basics: a power/SNR estimate and the numerical
agreement helpers used to pin from-scratch routines against references.

The verification helpers exist because of the project's one rule: every
hand-rolled DSP routine must be checked against a trusted reference, and the
*measured* agreement logged in HONESTY.md. ``max_abs_error`` / ``rel_error``
are how that number gets produced.
"""

from __future__ import annotations

import bz2
import lzma
import zlib

import numpy as np

__all__ = [
    "power",
    "power_db",
    "estimate_snr_db",
    "max_abs_error",
    "rel_error",
    "agree",
    "bit_error_rate",
    "align_symbols",
    "symbol_error_rate",
    "evm",
    "compressed_size",
    "ncd",
]


def power(x: np.ndarray) -> float:
    """Average power (mean squared magnitude) of a signal block."""
    x = np.asarray(x)
    return float(np.mean(np.abs(x) ** 2))


def power_db(x: np.ndarray) -> float:
    """Average power in dB (relative to unit power)."""
    return 10.0 * np.log10(power(x) + 1e-20)


def estimate_snr_db(x: np.ndarray, noise_floor_fraction: float = 0.1) -> float:
    """Crude SNR estimate from a spectrum's peak vs. its noise floor.

    Takes the magnitude spectrum, calls the lowest ``noise_floor_fraction`` of
    bins "noise", and reports peak-bin power over that floor in dB. This is a
    rough sanity gauge for Stage 0/1 (is there a real signal here?), not a
    calibrated measurement.
    """
    X = np.fft.fft(np.asarray(x, dtype=np.complex128))
    p = np.abs(X) ** 2
    p_sorted = np.sort(p)
    n_floor = max(1, int(len(p) * noise_floor_fraction))
    noise = float(np.mean(p_sorted[:n_floor]))
    peak = float(np.max(p))
    return 10.0 * np.log10((peak + 1e-20) / (noise + 1e-20))


# --------------------------------------------------------------------------- #
# Verification helpers (used by tests + HONESTY.md)
# --------------------------------------------------------------------------- #

def max_abs_error(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum absolute elementwise difference between two arrays."""
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    """Max-norm relative error: ||a-b||_inf / ||b||_inf."""
    a = np.asarray(a)
    b = np.asarray(b)
    denom = float(np.max(np.abs(b)))
    if denom == 0.0:
        return float(np.max(np.abs(a)))
    return float(np.max(np.abs(a - b)) / denom)


def agree(a: np.ndarray, b: np.ndarray, atol: float = 1e-9, rtol: float = 1e-9) -> bool:
    """True if ``a`` and ``b`` match to the given tolerances (numpy.allclose)."""
    return bool(np.allclose(a, b, atol=atol, rtol=rtol))


# --------------------------------------------------------------------------- #
# Digital-link verification (Stage 3): BER / SER with sync-ambiguity alignment
# --------------------------------------------------------------------------- #

def bit_error_rate(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of differing bits over the overlapping length of two bit arrays."""
    a = np.asarray(a).astype(int)
    b = np.asarray(b).astype(int)
    n = min(a.size, b.size)
    if n == 0:
        return 0.0
    return float(np.mean(a[:n] != b[:n]))


def align_symbols(rx: np.ndarray, tx: np.ndarray, max_lag: int = 64,
                  rotations=(1, 1j, -1, -1j),
                  settle: int = 0) -> tuple[int, complex, float]:
    """Find the integer lag and constellation rotation that best line rx up to tx.

    Sync loops leave two ambiguities a round-trip test has to factor out: an
    unknown integer symbol delay (from filter group delay + loop settling) and
    an M-fold phase rotation (BPSK +/-1, QPSK multiples of j) that carrier
    recovery cannot resolve without a reference. This searches lags and the
    candidate rotations and returns ``(lag, rotation, ser)`` for the best fit,
    so the *recovery* is what's being tested, not our ability to guess the
    arbitrary phase.

    Pass the *full* recovered stream (so the true positive lag is in range) and
    use ``settle`` to exclude the first N aligned symbols -- the loop's
    acquisition transient -- from the reported SER. ``rx``/``tx`` are normalized
    to unit average power first.
    """
    rx = np.asarray(rx, dtype=np.complex128)
    tx = np.asarray(tx, dtype=np.complex128)
    rx = rx / (np.sqrt(np.mean(np.abs(rx) ** 2)) + 1e-12)
    tx = tx / (np.sqrt(np.mean(np.abs(tx) ** 2)) + 1e-12)

    best = (0, 1 + 0j, 1.0)
    for lag in range(max_lag):
        seg = rx[lag:]
        n = min(seg.size, tx.size)
        if n < settle + 8:
            break
        for rot in rotations:
            ser = symbol_error_rate(seg[settle:n] * rot, tx[settle:n])
            if ser < best[2]:
                best = (lag, complex(rot), ser)
    return best


def symbol_error_rate(rx: np.ndarray, tx: np.ndarray) -> float:
    """Hard-decision symbol error rate between two symbol streams.

    Compares the sign of the in-phase axis always, and of the quadrature axis
    only when ``tx`` actually uses it -- so BPSK (which lives entirely on the
    real axis, with tx imag identically zero) isn't penalized for rx quadrature
    noise, while QPSK is judged on both axes. Works for BPSK and QPSK without
    being told which a priori.
    """
    rx = np.asarray(rx, dtype=np.complex128)
    tx = np.asarray(tx, dtype=np.complex128)
    n = min(rx.size, tx.size)
    if n == 0:
        return 0.0
    rx, tx = rx[:n], tx[:n]

    err = np.sign(rx.real) != np.sign(tx.real)
    # Only compare quadrature if tx genuinely modulates it (QPSK, not BPSK).
    scale = np.max(np.abs(tx.real)) + 1e-12
    if np.max(np.abs(tx.imag)) > 0.1 * scale:
        err = err | (np.sign(rx.imag) != np.sign(tx.imag))
    return float(np.mean(err))


def evm(rx: np.ndarray, reference: np.ndarray) -> float:
    """Error Vector Magnitude (%) of received symbols against a reference.

    EVM is the RMS distance from each received symbol to where it should be,
    normalized by the reference's RMS magnitude -- the standard scalar summary
    of constellation quality. ``reference`` is the ideal symbol stream (the
    transmitted symbols, or the nearest constellation points for a blind
    estimate).
    """
    rx = np.asarray(rx, dtype=np.complex128)
    reference = np.asarray(reference, dtype=np.complex128)
    n = min(rx.size, reference.size)
    if n == 0:
        return 0.0
    err_power = np.mean(np.abs(rx[:n] - reference[:n]) ** 2)
    ref_power = np.mean(np.abs(reference[:n]) ** 2)
    return float(100.0 * np.sqrt(err_power / (ref_power + 1e-20)))


# --------------------------------------------------------------------------- #
# Normalized Compression Distance (Stage 6 research thread)
# --------------------------------------------------------------------------- #
#
# NCD is a parameter-free similarity measure built on a real compressor: two
# objects are "close" if compressing them together saves a lot over compressing
# them apart. It approximates the (uncomputable) normalized information distance,
# with the compressor C standing in for Kolmogorov complexity. The headline
# Stage 6 question is how far this "compression as similarity" idea gets on RF
# signals versus a learned CNN -- so the implementation lives here next to the
# other metrics, and ml/ncd_baseline.py builds a nearest-neighbor classifier on
# top of it.

_COMPRESSORS = {
    "zlib": lambda d: zlib.compress(d, 9),
    "bz2": lambda d: bz2.compress(d, 9),
    "lzma": lzma.compress,
}


def compressed_size(data: bytes, compressor: str = "zlib") -> int:
    """Length in bytes of ``data`` after compression with the named compressor."""
    if compressor not in _COMPRESSORS:
        raise ValueError(f"unknown compressor {compressor!r}; "
                         f"choose from {sorted(_COMPRESSORS)}")
    return len(_COMPRESSORS[compressor](data))


def ncd(a: bytes, b: bytes, compressor: str = "zlib") -> float:
    """Normalized Compression Distance between two byte strings.

        NCD(a, b) = ( C(ab) - min(C(a), C(b)) ) / max(C(a), C(b))

    where C(.) is the compressed size. ~0 means very similar (compressing them
    together saved almost everything), ~1 means unrelated. Slightly above 1 can
    occur from real-compressor overhead. Not perfectly symmetric (it depends on
    concatenation order and the compressor's window), but close.
    """
    ca = compressed_size(a, compressor)
    cb = compressed_size(b, compressor)
    cab = compressed_size(a + b, compressor)
    return (cab - min(ca, cb)) / max(ca, cb)
