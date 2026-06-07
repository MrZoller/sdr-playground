"""Digital demodulation, hand-rolled: matched filtering, symbol timing
recovery, and carrier recovery.

Stage 3's lesson. A receiver for a digitally-modulated signal has to undo three
things the channel did, in roughly this order:

    matched filter  ──►  timing recovery  ──►  carrier recovery  ──►  slice
    (maximize SNR /      (find the right       (remove residual      (decide
     reject ISI)          sampling instant)     frequency/phase)      bits)

Everything here is built from the math and pinned by round-trip in
tests/test_digital.py: modulate known bits with mod.py, distort them (timing
offset, carrier frequency offset, AWGN), recover, and confirm the bits come
back (symbol-error-rate -> 0 at high SNR).

References for the loops:
  * Gardner, "A BPSK/QPSK Timing-Error Detector for Sampled Receivers" (1986).
  * Mueller & Muller, "Timing Recovery in Digital Synchronous Data Receivers"
    (1976).
  * The Costas loop, a decision-directed PLL for suppressed-carrier recovery.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "rrc_taps",
    "matched_filter",
    "costas_loop",
    "gardner_recovery",
    "mueller_muller_recovery",
    "slice_bpsk",
    "slice_qpsk",
    "slice_qam16",
]


# --------------------------------------------------------------------------- #
# Root-raised-cosine matched filter
# --------------------------------------------------------------------------- #

def rrc_taps(beta: float, sps: int, span_syms: int = 8) -> np.ndarray:
    """Root-raised-cosine FIR, normalized to unit energy.

    A raised-cosine pulse is the textbook ISI-free (Nyquist) shape: it is zero
    at every symbol instant except its own. To split that property fairly
    between transmitter and receiver, each end uses the *square root* of it --
    so the cascade TX-RRC * RX-RRC is a full raised cosine and the combination
    is ISI-free. ``beta`` is the roll-off (0 = brick-wall sinc, 1 = widest),
    ``sps`` samples per symbol, ``span_syms`` the filter length in symbols.

    The closed-form impulse response (with symbol period T = 1, t = n/sps) has
    removable singularities at t=0 and t=+/-T/(4*beta) that we fill in with
    their analytic limits.
    """
    N = span_syms * sps
    if N % 2 == 0:
        N += 1  # odd -> a center tap, exact symmetry
    t = (np.arange(N) - (N - 1) / 2) / sps  # time in symbol units
    h = np.empty(N)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-10:
            h[i] = 1.0 + beta * (4.0 / np.pi - 1.0)
        elif beta > 0 and abs(abs(ti) - 1.0 / (4.0 * beta)) < 1e-10:
            # Limit at t = +/- T/(4*beta).
            h[i] = (beta / np.sqrt(2.0)) * (
                (1 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            num = (np.sin(np.pi * ti * (1 - beta))
                   + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta)))
            den = np.pi * ti * (1 - (4 * beta * ti) ** 2)
            h[i] = num / den
    h /= np.sqrt(np.sum(h ** 2))  # unit energy -> matched filter preserves scale
    return h


def matched_filter(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Correlate against the pulse shape (== convolution by the symmetric RRC).

    The matched filter is the time-reversed conjugate of the transmit pulse;
    for the real, symmetric RRC that is just the RRC itself, so this is a plain
    convolution. We keep the full length and let the caller account for the
    group delay (span_syms*sps for each of TX and RX).
    """
    x = np.asarray(x)
    taps = np.asarray(taps)
    return np.convolve(x, taps, mode="full")


# --------------------------------------------------------------------------- #
# Carrier recovery -- Costas loop
# --------------------------------------------------------------------------- #

def costas_loop(
    x: np.ndarray,
    order: int = 2,
    loop_bw: float = 0.01,
    damping: float = 0.707,
) -> tuple[np.ndarray, np.ndarray]:
    """Decision-directed Costas PLL that removes residual carrier freq/phase.

    Works on one-sample-per-symbol input. Each sample is de-rotated by the
    current NCO phase, a phase-error detector estimates how far off we still
    are, and a second-order (PI) loop filter steers an NCO to track it. The
    error detector is what makes it carrier-*phase* aware despite the data
    modulation:

        order 2 (BPSK): e = sign(Re y) * Im y
        order 4 (QPSK): e = sign(Re y) * Im y - sign(Im y) * Re y

    Returns ``(corrected_symbols, phase_track)``. Note the usual M-fold phase
    ambiguity (BPSK: +/-, QPSK: multiples of 90 deg) -- absolute phase needs a
    known reference or differential coding; the tests resolve it by alignment.
    """
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    out = np.empty(n, dtype=np.complex128)
    phase_track = np.empty(n)

    # Standard PI loop-filter gains from loop bandwidth + damping.
    theta = loop_bw / (damping + 1.0 / (4.0 * damping))
    denom = 1.0 + 2.0 * damping * theta + theta * theta
    alpha = (4.0 * damping * theta) / denom      # proportional gain
    beta = (4.0 * theta * theta) / denom         # integral gain

    phase = 0.0
    freq = 0.0
    for i in range(n):
        y = x[i] * np.exp(-1j * phase)
        out[i] = y
        if order == 2:
            err = np.sign(y.real) * y.imag
        elif order == 4:
            err = np.sign(y.real) * y.imag - np.sign(y.imag) * y.real
        else:
            raise ValueError("order must be 2 (BPSK) or 4 (QPSK)")
        freq += beta * err
        phase += freq + alpha * err
        phase_track[i] = phase
    return out, phase_track


# --------------------------------------------------------------------------- #
# Timing recovery
# --------------------------------------------------------------------------- #

def _interp(x: np.ndarray, base: int, mu: float) -> complex:
    """Linear interpolation at integer sample ``base`` plus fractional ``mu``."""
    if base < 0:
        return x[0]
    if base >= x.size - 1:
        return x[-1]
    return x[base] * (1.0 - mu) + x[base + 1] * mu


def _loop_gains(loop_bw: float, damping: float) -> tuple[float, float]:
    """PI loop-filter (proportional, integral) gains from loop bandwidth."""
    theta = loop_bw / (damping + 1.0 / (4.0 * damping))
    denom = 1.0 + 2.0 * damping * theta + theta * theta
    alpha = (4.0 * damping * theta) / denom
    beta = (4.0 * theta * theta) / denom
    return alpha, beta


def gardner_recovery(
    x: np.ndarray,
    sps: int,
    loop_bw: float = 0.01,
    damping: float = 0.707,
) -> np.ndarray:
    """Gardner non-data-aided symbol timing recovery.

    Gardner's detector needs two samples per symbol -- one at the symbol center
    and one at the midpoint between symbols -- and forms

        e = Re{ (y[curr] - y[prev]) * conj(y[mid]) }.

    When sampling is on-time the midpoint sits at a zero crossing and the error
    is zero; a timing offset makes the midpoint nonzero and signs the
    correction. It needs no decisions and is independent of carrier phase, so it
    runs *before* the Costas loop.

    Timing is tracked with one accumulator ``w`` (the per-symbol sample
    advance): a PI loop filter nudges it around the nominal ``sps``. Each step
    we advance the integer sample index by ``floor`` of the accumulated advance
    and keep the remainder as the interpolation fraction ``mu`` -- the standard
    interpolator + NCO control structure.
    """
    x = np.asarray(x, dtype=np.complex128)
    alpha, beta = _loop_gains(loop_bw, damping)

    out: list[complex] = []
    half = sps // 2
    i_in = sps               # integer sample index
    mu = 0.0                 # fractional sample offset in [0, 1)
    integ = 0.0              # integral (clock-frequency) term
    prev_sym = 0.0 + 0j
    while i_in + sps + 1 < x.size:
        sym = _interp(x, i_in, mu)
        mid = _interp(x, i_in - half, mu)
        # Gardner error. The sign convention is such that a positive error means
        # we are sampling early, so it is *subtracted* from the advance to pull
        # the next sample later (negative feedback toward the symbol peak).
        err = -((sym - prev_sym) * np.conj(mid)).real
        out.append(sym)
        prev_sym = sym
        # PI loop filter -> per-symbol advance w; split into int step + frac mu.
        integ += beta * err
        w = sps + integ + alpha * err
        mu += w
        step = int(np.floor(mu))
        i_in += step
        mu -= step
    return np.asarray(out, dtype=np.complex128)


def mueller_muller_recovery(
    x: np.ndarray,
    sps: int,
    loop_bw: float = 0.01,
    damping: float = 0.707,
) -> np.ndarray:
    """Mueller & Muller decision-directed timing recovery (one sample/symbol).

    M&M uses the current and previous *decisions* to form a timing error

        e = Re{ a[n-1]^* y[n] - a[n]^* y[n-1] }

    where a[.] are sliced (decided) symbols. It samples only once per symbol
    (cheaper than Gardner) but, being decision-directed, wants a roughly correct
    constellation already -- so it's most reliable at decent SNR. Same
    interpolator + NCO control structure as ``gardner_recovery``.
    """
    x = np.asarray(x, dtype=np.complex128)
    alpha, beta = _loop_gains(loop_bw, damping)

    def decide(s: complex) -> complex:
        return np.sign(s.real) + 1j * np.sign(s.imag)

    out: list[complex] = []
    i_in = sps
    mu = 0.0
    integ = 0.0
    prev_sym = 0.0 + 0j
    prev_dec = 0.0 + 0j
    while i_in + sps + 1 < x.size:
        sym = _interp(x, i_in, mu)
        dec = decide(sym)
        err = (prev_dec.conjugate() * sym - dec.conjugate() * prev_sym).real
        out.append(sym)
        prev_sym, prev_dec = sym, dec
        integ += beta * err
        w = sps + integ + alpha * err
        mu += w
        step = int(np.floor(mu))
        i_in += step
        mu -= step
    return np.asarray(out, dtype=np.complex128)


# --------------------------------------------------------------------------- #
# Slicers (symbol -> bits)
# --------------------------------------------------------------------------- #

def slice_bpsk(symbols: np.ndarray) -> np.ndarray:
    """Decide BPSK bits: bit = 1 if Re(symbol) >= 0 else 0."""
    return (np.asarray(symbols).real >= 0).astype(np.uint8)


def slice_qpsk(symbols: np.ndarray) -> np.ndarray:
    """Decide Gray-coded QPSK bits (2 per symbol), matching mod.qpsk_modulate.

    Gray mapping: bit0 from the in-phase sign, bit1 from the quadrature sign,
    so a single quadrant error flips only one bit.
    """
    s = np.asarray(symbols)
    b0 = (s.real < 0).astype(np.uint8)
    b1 = (s.imag < 0).astype(np.uint8)
    out = np.empty(2 * s.size, dtype=np.uint8)
    out[0::2] = b0
    out[1::2] = b1
    return out


# Gray-coded inverse for one 16-QAM axis: nearest level -> its 2 bits.
_QAM16_LEVELS = np.array([-3, -1, 1, 3])
_QAM16_LEVEL_BITS = {-3: (0, 0), -1: (0, 1), 1: (1, 1), 3: (1, 0)}
_QAM16_NORM = float(np.sqrt(10.0))


def slice_qam16(symbols: np.ndarray) -> np.ndarray:
    """Decide Gray-coded 16-QAM bits (4 per symbol), matching mod.bits_to_qam16.

    Each axis is sliced to the nearest of {-3,-1,+1,+3} (after undoing the
    unit-power scaling), then mapped back through the Gray code. Two bits come
    from the in-phase level and two from the quadrature level.
    """
    s = np.asarray(symbols) * _QAM16_NORM
    out = np.empty(4 * s.size, dtype=np.uint8)
    for k, sym in enumerate(s):
        i_lvl = _QAM16_LEVELS[int(np.argmin(np.abs(_QAM16_LEVELS - sym.real)))]
        q_lvl = _QAM16_LEVELS[int(np.argmin(np.abs(_QAM16_LEVELS - sym.imag)))]
        ib = _QAM16_LEVEL_BITS[int(i_lvl)]
        qb = _QAM16_LEVEL_BITS[int(q_lvl)]
        out[4 * k:4 * k + 4] = (ib[0], ib[1], qb[0], qb[1])
    return out
