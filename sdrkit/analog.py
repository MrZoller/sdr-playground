"""Analog demodulation, hand-rolled: FM, AM, SSB, plus the filtering and
decimation that get a 2 MS/s IQ stream down to listenable audio.

Stage 2's lesson. Nothing here calls a DSP library to do the actual work --
filters are windowed-sinc FIRs convolved by hand, decimation is "lowpass then
throw samples away", FM demod is the one-line polar discriminator. Each routine
is pinned in tests/test_demod.py: filters against numpy.convolve, de-emphasis
against scipy.signal.lfilter, and the demodulators by round-trip against the
modulators in mod.py.

The signal chain for broadcast FM, end to end:

    IQ @ fs ──► fm_discriminator ──► decimate to audio rate ──► de-emphasis ──► audio
    (2.048 MS/s)   (instantaneous     (anti-alias lowpass        (undo the
                    frequency)         + downsample)              transmitter's
                                                                  pre-emphasis)
"""

from __future__ import annotations

import numpy as np

from .transforms import window as _window

__all__ = [
    "lowpass_taps",
    "fir_filter",
    "decimate",
    "decimate_multistage",
    "fm_discriminator",
    "fm_demod",
    "am_demod",
    "ssb_demod",
    "deemphasis",
    "normalize_audio",
]


# --------------------------------------------------------------------------- #
# FIR filtering (windowed-sinc)
# --------------------------------------------------------------------------- #

def lowpass_taps(cutoff_hz: float, fs: float, numtaps: int = 65,
                 window_name: str = "hamming") -> np.ndarray:
    """Design a linear-phase lowpass FIR by the windowed-sinc method.

    The ideal lowpass impulse response is a sinc: h[n] = 2*fc*sinc(2*fc*n),
    where fc is the cutoff in cycles/sample. That sinc is infinitely long, so we
    truncate it to ``numtaps`` samples and multiply by a window to tame the
    truncation ripple (the same leakage trade-off as in transforms.py). The
    taps are normalized to unity DC gain so the filter doesn't change a signal's
    level.
    """
    if numtaps % 2 == 0:
        numtaps += 1  # odd length -> integer group delay, exact linear phase
    fc = cutoff_hz / fs  # normalized cutoff (cycles/sample)
    n = np.arange(numtaps) - (numtaps - 1) / 2  # symmetric about center
    # np.sinc(x) = sin(pi x)/(pi x), so the ideal LPF tap is 2*fc*sinc(2*fc*n).
    h = 2 * fc * np.sinc(2 * fc * n)
    h *= _window(window_name, numtaps)
    h /= np.sum(h)  # unity gain at DC
    return h


def fir_filter(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Apply an FIR filter by direct convolution (mode='same').

    This is literally convolution: y[n] = sum_k taps[k] * x[n-k]. We let
    numpy.convolve do the arithmetic (that's not the lesson -- the filter
    *design* above is), and the test pins this against a hand-written
    convolution to be sure 'same' alignment is what we think it is.

    We slice the 'full' convolution by hand rather than using mode='same':
    numpy's 'same' returns ``max(len(x), len(taps))`` samples, so a block
    shorter than the tap vector (a tiny capture, or the last streaming block)
    would come back *longer* than the input and throw off downstream duration
    bookkeeping. For a linear-phase (symmetric) FIR the group delay is
    ``(numtaps-1)/2`` samples, so taking ``len(x)`` samples starting at that
    offset both compensates the delay and guarantees one output per input.
    """
    x = np.asarray(x)
    taps = np.asarray(taps)
    full = np.convolve(x, taps, mode="full")
    start = (taps.size - 1) // 2
    return full[start:start + x.size]


def decimate(x: np.ndarray, factor: int, fs: float,
             numtaps: int = 65, cutoff_frac: float = 0.45) -> np.ndarray:
    """Lowpass-then-downsample by an integer factor.

    Downsampling by M folds everything above the new Nyquist (fs/2M) back into
    band as aliasing, so we *must* lowpass first. Cutoff is set to
    ``cutoff_frac * fs/factor`` -- a bit below the new Nyquist to leave room for
    the filter's transition band.
    """
    if factor < 1:
        raise ValueError("decimation factor must be >= 1")
    if factor == 1:
        return np.asarray(x)
    cutoff = cutoff_frac * fs / factor
    taps = lowpass_taps(cutoff, fs, numtaps=numtaps)
    filtered = fir_filter(x, taps)
    return filtered[::factor]


def decimate_multistage(x: np.ndarray, factors: list[int], fs: float,
                        numtaps: int = 65) -> tuple[np.ndarray, float]:
    """Decimate in several integer stages; returns (samples, new_fs).

    A single huge decimation (e.g. 64x) needs a very narrow -- hence very long
    and expensive -- anti-alias filter. Splitting it into stages (8x then 8x)
    keeps each filter cheap, which is the standard reason real receivers
    decimate in steps. Mathematically equivalent, far fewer multiplies.
    """
    cur = np.asarray(x)
    cur_fs = float(fs)
    for f in factors:
        cur = decimate(cur, f, cur_fs, numtaps=numtaps)
        cur_fs /= f
    return cur, cur_fs


# --------------------------------------------------------------------------- #
# FM
# --------------------------------------------------------------------------- #

def fm_discriminator(x: np.ndarray) -> np.ndarray:
    """The polar discriminator: instantaneous frequency of complex baseband.

        y[n] = angle( x[n] * conj(x[n-1]) )

    x[n]*conj(x[n-1]) has magnitude |x[n]||x[n-1]| and angle equal to the phase
    *change* from one sample to the next. That phase change per sample is the
    instantaneous frequency (in radians/sample), which for an FM signal is
    proportional to the message. Taking the product-then-angle (rather than
    differencing unwrapped phase) handles wraparound for free. Output is one
    sample shorter than the input.
    """
    x = np.asarray(x)
    return np.angle(x[1:] * np.conj(x[:-1]))


def fm_demod(iq: np.ndarray, fs: float, audio_rate: int = 32_000,
             deemphasis_us: float = 75.0,
             normalize: bool = True) -> tuple[np.ndarray, float]:
    """Full broadcast-FM chain: discriminator -> decimate -> de-emphasis -> normalize.

    ``fs / audio_rate`` must be an integer (defaults assume 2.048 MS/s -> 32 kHz,
    a clean 64x). Returns ``(audio, audio_rate)``. De-emphasis can be disabled by
    passing ``deemphasis_us=0`` (e.g. for narrowband FM, which uses no/other
    pre-emphasis).

    ``normalize`` peak-scales the result to +/-0.9 (good for one-shot file/
    synthetic demod). Set it ``False`` when demodulating a *stream* block by
    block: per-block peak normalization re-scales every block independently, so a
    quiet block gets yanked up to full level -- audible gain pumping. Streaming
    callers should pass ``normalize=False`` and apply their own gain control
    across blocks instead (see ``apps/_audio.AGC``).
    """
    iq = np.asarray(iq)
    total = fs / audio_rate
    if abs(total - round(total)) > 1e-6:
        raise ValueError(
            f"fs/audio_rate must be integer; {fs}/{audio_rate} = {total:.3f}. "
            "Pick e.g. fs=2.048e6 with audio_rate=32000 (64x)."
        )
    total = int(round(total))

    # 1) instantaneous frequency at the full sample rate
    disc = fm_discriminator(iq)

    # 2) decimate down to audio rate, split into ~8x stages where possible
    factors = _factorize_decimation(total)
    audio, _ = decimate_multistage(disc, factors, fs)

    # 3) de-emphasis (undo transmitter pre-emphasis; also a gentle audio LPF)
    if deemphasis_us and deemphasis_us > 0:
        audio = deemphasis(audio, audio_rate, deemphasis_us)

    if normalize:
        audio = normalize_audio(audio)
    return audio, float(audio_rate)


def _factorize_decimation(total: int) -> list[int]:
    """Split a decimation factor into stages of at most 8x (rest as one stage)."""
    factors: list[int] = []
    remaining = total
    for f in (8, 7, 6, 5, 4, 3, 2):
        while remaining % f == 0 and remaining // f >= 1 and f <= remaining:
            factors.append(f)
            remaining //= f
            if remaining == 1:
                return factors
    if remaining > 1:
        factors.append(remaining)
    return factors or [1]


# --------------------------------------------------------------------------- #
# AM
# --------------------------------------------------------------------------- #

def am_demod(iq: np.ndarray, fs: float | None = None,
             audio_rate: int | None = None) -> np.ndarray:
    """Envelope detection: the AM message rides on the magnitude of the signal.

        m_hat[n] = |x[n]| - mean(|x[n]|)

    Magnitude recovers (1 + depth*m); subtracting the mean drops the carrier DC
    term, leaving the message scaled by ``depth``. Optionally decimate to an
    audio rate if ``fs``/``audio_rate`` are given.
    """
    iq = np.asarray(iq)
    env = np.abs(iq)
    if fs is not None and audio_rate is not None and audio_rate < fs:
        ratio = fs / audio_rate
        if abs(ratio - round(ratio)) > 1e-6:
            raise ValueError(
                f"fs/audio_rate must be an integer for decimation; "
                f"{fs}/{audio_rate} = {ratio:.3f}. Rounding would silently "
                "return audio at a different rate than requested."
            )
        factor = int(round(ratio))
        env, _ = decimate_multistage(env, _factorize_decimation(factor), fs)
    return env - np.mean(env)


# --------------------------------------------------------------------------- #
# SSB
# --------------------------------------------------------------------------- #

def ssb_demod(iq: np.ndarray, fs: float, carrier_offset_hz: float = 0.0,
              sideband: str = "usb", bandwidth_hz: float = 3000.0,
              numtaps: int = 129) -> np.ndarray:
    """Product detector for single-sideband.

    Shift the suppressed-carrier frequency down to DC with a complex local
    oscillator, then select the wanted sideband with a *one-sided* (complex)
    bandpass: the real lowpass prototype covers half the voice bandwidth and is
    heterodyned up (USB) or down (LSB) so its passband sits entirely on the
    wanted side of the carrier. Taking the real part then collapses the
    one-sided complex baseband back to the real audio message. A plain real
    lowpass would not work here: its response is symmetric about DC, so it
    would pass the opposite sideband too and taking the real part would fold
    that interference straight into the audio.
    """
    sb = sideband.lower()
    if sb not in ("usb", "lsb"):
        raise ValueError("sideband must be 'usb' or 'lsb'")
    iq = np.asarray(iq)
    n = np.arange(iq.size)
    # Mix the carrier to baseband.
    lo = np.exp(-2j * np.pi * carrier_offset_hz * n / fs)
    shifted = iq * lo
    # One-sided filter: real lowpass at half the bandwidth, frequency-shifted
    # so the passband is 0..+B for USB or -B..0 for LSB.
    lp = lowpass_taps(bandwidth_hz / 2.0, fs, numtaps=numtaps)
    m = np.arange(lp.size) - (lp.size - 1) / 2
    shift_hz = bandwidth_hz / 2.0 if sb == "usb" else -bandwidth_hz / 2.0
    taps = lp * np.exp(2j * np.pi * shift_hz * m / fs)
    filtered = fir_filter(shifted, taps)
    return np.real(filtered)


# --------------------------------------------------------------------------- #
# De-emphasis + audio helpers
# --------------------------------------------------------------------------- #

def deemphasis(audio: np.ndarray, fs: float, tau_us: float = 75.0) -> np.ndarray:
    """One-pole de-emphasis filter (RC lowpass), undoing FM pre-emphasis.

    FM broadcasters boost high frequencies before transmission (pre-emphasis) to
    improve high-frequency SNR; the receiver must cut them back by the same
    amount. That's a first-order RC lowpass with time constant tau (75 us in the
    Americas/Korea, 50 us elsewhere):

        y[n] = alpha*x[n] + (1-alpha)*y[n-1],   alpha = dt / (tau + dt)

    Implemented as a hand-written one-pole IIR; the test pins it against
    scipy.signal.lfilter with the equivalent coefficients.
    """
    if tau_us <= 0:
        return np.asarray(audio, dtype=np.float64)
    audio = np.asarray(audio, dtype=np.float64)
    dt = 1.0 / fs
    tau = tau_us * 1e-6
    alpha = dt / (tau + dt)
    y = np.empty_like(audio)
    acc = 0.0
    for n in range(audio.size):
        acc = alpha * audio[n] + (1.0 - alpha) * acc
        y[n] = acc
    return y


def normalize_audio(audio: np.ndarray, peak: float = 0.9) -> np.ndarray:
    """Remove DC and scale so the loudest sample sits at +/-``peak``."""
    audio = np.asarray(audio, dtype=np.float64)
    audio = audio - np.mean(audio)
    mx = float(np.max(np.abs(audio)))
    if mx > 0:
        audio = audio * (peak / mx)
    return audio
