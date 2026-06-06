"""Signal synthesis: analog modulators (and, later, digital ones for Stage 4).

This module fabricates known signals so the demodulators in ``analog.py`` can be
verified by round-trip: modulate a message we control, demodulate it, and check
the recovered message matches to tolerance. That round-trip *is* the reference
(the modulation/demodulation math is an exact inverse pair in the absence of
noise), which is how we keep the "verify against a reference" rule for demod
code that has no library equivalent to diff against.

Everything here works in **complex baseband**, exactly like what comes off the
SDR after tuning: the carrier sits at 0 Hz and we only model the complex
envelope. A "carrier offset" argument places the signal away from DC when we
want to test tuning/product detection.

Stage 4 will extend this file with BPSK/QPSK/16-QAM + RRC pulse shaping; the
analog modulators land here now because Stage 2's tests need them.
"""

from __future__ import annotations

import numpy as np

from .transforms import analytic_signal

__all__ = [
    "fm_modulate",
    "am_modulate",
    "ssb_modulate",
    "add_awgn",
]


def _as_baseband_offset(n: int, offset_hz: float, fs: float) -> np.ndarray:
    """Complex exponential exp(j*2*pi*offset*t) used to place a signal off DC."""
    if offset_hz == 0.0:
        return np.ones(n, dtype=np.complex128)
    t = np.arange(n) / fs
    return np.exp(2j * np.pi * offset_hz * t)


def fm_modulate(
    message: np.ndarray,
    fs: float,
    deviation_hz: float,
    carrier_offset_hz: float = 0.0,
) -> np.ndarray:
    """FM-modulate a real message (assumed normalized to roughly [-1, 1]).

    FM encodes the message in the carrier's *instantaneous frequency*: the phase
    is the running integral of the frequency, so

        phi[n] = 2*pi * deviation * (1/fs) * cumsum(message)
        s[n]   = exp(j*phi[n])

    ``deviation_hz`` is the peak frequency deviation (75 kHz for broadcast WBFM).
    The phase increment per sample is ``2*pi*deviation*message[n]/fs`` -- which
    is exactly what ``analog.fm_discriminator`` pulls back out.
    """
    message = np.asarray(message, dtype=np.float64)
    phase = 2 * np.pi * deviation_hz * np.cumsum(message) / fs
    s = np.exp(1j * phase)
    s *= _as_baseband_offset(s.size, carrier_offset_hz, fs)
    return s.astype(np.complex64)


def am_modulate(
    message: np.ndarray,
    fs: float,
    depth: float = 0.5,
    carrier_offset_hz: float = 0.0,
) -> np.ndarray:
    """Standard (double-sideband, full-carrier) AM in complex baseband.

        s[n] = (1 + depth*message[n]) * carrier

    ``depth`` < 1 keeps ``1 + depth*m`` positive so the envelope never folds
    through zero (no overmodulation) -- that's the condition under which simple
    envelope detection recovers the message.
    """
    message = np.asarray(message, dtype=np.float64)
    envelope = 1.0 + depth * message
    s = envelope.astype(np.complex128)
    s *= _as_baseband_offset(s.size, carrier_offset_hz, fs)
    return s.astype(np.complex64)


def ssb_modulate(
    message: np.ndarray,
    fs: float,
    sideband: str = "usb",
    carrier_offset_hz: float = 0.0,
) -> np.ndarray:
    """Single-sideband (suppressed carrier) modulation via the analytic signal.

    SSB keeps only one half of the spectrum. The complex-baseband USB signal of
    a real message m is just its analytic signal m + j*Hilbert(m) (all energy at
    positive frequencies); LSB is the conjugate (energy at negative
    frequencies). This is the "phasing method" of SSB generation, expressed
    directly in the complex envelope.
    """
    message = np.asarray(message, dtype=np.float64)
    xa = analytic_signal(message)  # m + j*Hilbert(m): upper sideband
    sb = sideband.lower()
    if sb == "usb":
        s = xa
    elif sb == "lsb":
        s = np.conj(xa)
    else:
        raise ValueError("sideband must be 'usb' or 'lsb'")
    s = s * _as_baseband_offset(s.size, carrier_offset_hz, fs)
    return s.astype(np.complex64)


def add_awgn(x: np.ndarray, snr_db: float, seed: int | None = None) -> np.ndarray:
    """Add complex AWGN at a target SNR (dB) relative to the signal's power."""
    x = np.asarray(x, dtype=np.complex128)
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(np.abs(x) ** 2))
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape)
    )
    return (x + noise).astype(np.complex64)
