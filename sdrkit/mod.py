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

This file carries both the analog modulators (FM/AM/SSB, used by Stage 2's
tests) and the digital ones (BPSK/QPSK/16-QAM + RRC pulse shaping, used by
Stage 3's recovery loops and Stage 4's constellation visualizer).
"""

from __future__ import annotations

import numpy as np

from .digital import rrc_taps
from .transforms import analytic_signal

__all__ = [
    "fm_modulate",
    "am_modulate",
    "ssb_modulate",
    "add_awgn",
    "bits_to_bpsk",
    "bits_to_qpsk",
    "bits_to_qam16",
    "pulse_shape",
    "bpsk_modulate",
    "qpsk_modulate",
    "qam16_modulate",
    "apply_cfo",
    "fractional_delay",
]

# Gray-coded mapping of a 2-bit pair to a PAM level on one axis. Adjacent levels
# differ in exactly one bit, so a nearest-neighbor slip costs a single bit.
_GRAY2_TO_LEVEL = {(0, 0): -3, (0, 1): -1, (1, 1): 1, (1, 0): 3}
_LEVEL_TO_GRAY2 = {v: k for k, v in _GRAY2_TO_LEVEL.items()}
# Average symbol power of the {+-1, +-3}^2 grid is 10; normalize to unit power.
QAM16_NORM = float(np.sqrt(10.0))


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


# --------------------------------------------------------------------------- #
# Digital modulation (Stage 3/4): bit -> symbol mapping + RRC pulse shaping
# --------------------------------------------------------------------------- #

def bits_to_bpsk(bits: np.ndarray) -> np.ndarray:
    """Map bits to BPSK symbols: 1 -> +1, 0 -> -1."""
    bits = np.asarray(bits).astype(int)
    return (2 * bits - 1).astype(np.complex128)


def bits_to_qpsk(bits: np.ndarray) -> np.ndarray:
    """Map bit pairs to Gray-coded QPSK symbols on the unit circle.

    Pair (b0, b1) -> ((1-2*b0) + j*(1-2*b1)) / sqrt(2). Gray coding means
    adjacent constellation points differ in one bit, so the dominant (nearest-
    neighbor) symbol errors cost only one bit. Matches ``digital.slice_qpsk``.
    """
    bits = np.asarray(bits).astype(int)
    if bits.size % 2 != 0:
        raise ValueError("QPSK needs an even number of bits")
    b0 = bits[0::2]
    b1 = bits[1::2]
    return ((1 - 2 * b0) + 1j * (1 - 2 * b1)) / np.sqrt(2.0)


def bits_to_qam16(bits: np.ndarray) -> np.ndarray:
    """Map 4-bit groups to Gray-coded 16-QAM symbols, normalized to unit power.

    The first two bits Gray-code the in-phase level and the last two the
    quadrature level, each onto {-3,-1,+1,+3}. The whole grid is scaled by
    1/sqrt(10) so the average symbol power is 1 (comparable to BPSK/QPSK).
    Matches ``digital.slice_qam16``.
    """
    bits = np.asarray(bits).astype(int)
    if bits.size % 4 != 0:
        raise ValueError("16-QAM needs a multiple of 4 bits")
    groups = bits.reshape(-1, 4)
    i_lvl = np.array([_GRAY2_TO_LEVEL[(b[0], b[1])] for b in groups])
    q_lvl = np.array([_GRAY2_TO_LEVEL[(b[2], b[3])] for b in groups])
    return (i_lvl + 1j * q_lvl) / QAM16_NORM


def pulse_shape(symbols: np.ndarray, sps: int, taps: np.ndarray) -> np.ndarray:
    """Upsample symbols by ``sps`` (zero-stuffing) and apply the pulse filter.

    Inserting sps-1 zeros between symbols puts a symbol every sps samples; the
    RRC then interpolates them into a smooth, band-limited waveform. This is the
    transmit half of the matched-filter pair.
    """
    symbols = np.asarray(symbols, dtype=np.complex128)
    up = np.zeros(symbols.size * sps, dtype=np.complex128)
    up[::sps] = symbols
    return np.convolve(up, taps, mode="full")


def bpsk_modulate(bits: np.ndarray, sps: int = 8, beta: float = 0.35,
                  span_syms: int = 8) -> np.ndarray:
    """BPSK transmitter: bits -> symbols -> RRC pulse-shaped baseband."""
    taps = rrc_taps(beta, sps, span_syms)
    return pulse_shape(bits_to_bpsk(bits), sps, taps).astype(np.complex64)


def qpsk_modulate(bits: np.ndarray, sps: int = 8, beta: float = 0.35,
                  span_syms: int = 8) -> np.ndarray:
    """QPSK transmitter: bit pairs -> Gray symbols -> RRC pulse-shaped baseband."""
    taps = rrc_taps(beta, sps, span_syms)
    return pulse_shape(bits_to_qpsk(bits), sps, taps).astype(np.complex64)


def qam16_modulate(bits: np.ndarray, sps: int = 8, beta: float = 0.35,
                   span_syms: int = 8) -> np.ndarray:
    """16-QAM transmitter: 4-bit groups -> Gray symbols -> RRC pulse-shaped baseband."""
    taps = rrc_taps(beta, sps, span_syms)
    return pulse_shape(bits_to_qam16(bits), sps, taps).astype(np.complex64)


# --------------------------------------------------------------------------- #
# Channel impairments (for exercising the recovery loops)
# --------------------------------------------------------------------------- #

def apply_cfo(x: np.ndarray, cfo_cycles_per_sample: float,
              phase0: float = 0.0) -> np.ndarray:
    """Apply a carrier frequency offset (and optional phase) to a signal."""
    x = np.asarray(x, dtype=np.complex128)
    n = np.arange(x.size)
    return (x * np.exp(1j * (2 * np.pi * cfo_cycles_per_sample * n + phase0)))


def fractional_delay(x: np.ndarray, delay: float) -> np.ndarray:
    """Delay a signal by a fractional number of samples via a sinc interpolant.

    Used to give the timing-recovery loops a non-integer sampling offset to lock
    onto. Implemented as a windowed-sinc fractional-delay FIR so the band-limited
    waveform is resampled accurately (not just linearly). A negative ``delay``
    advances the signal (leading samples drop off, zeros pad the tail).
    """
    x = np.asarray(x, dtype=np.complex128)
    n_int = int(np.floor(delay))
    frac = delay - n_int
    # Windowed-sinc fractional-delay filter centered on the fractional part.
    L = 21
    k = np.arange(-L // 2 + 1, L // 2 + 1)
    h = np.sinc(k - frac) * np.hamming(L)
    h /= np.sum(h)
    y = np.convolve(x, h, mode="same")
    if n_int > 0:
        y = np.concatenate([np.zeros(n_int, dtype=np.complex128), y])[: x.size]
    elif n_int < 0:
        y = np.concatenate([y[-n_int:], np.zeros(-n_int, dtype=np.complex128)])
    return y
