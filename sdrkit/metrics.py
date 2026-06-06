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

import numpy as np

__all__ = [
    "power",
    "power_db",
    "estimate_snr_db",
    "max_abs_error",
    "rel_error",
    "agree",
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
