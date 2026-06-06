"""Discrete Fourier transform and window functions, hand-rolled in numpy.

This is the Stage 1 lesson. The whole point is to *not* call ``numpy.fft`` for
the implementation, but to write the DFT out from its definition so the math is
visible, and then pin it against ``numpy.fft`` in the test suite to prove the
hand-rolled version is correct.

The DFT of a length-N sequence x[n] is:

        X[k] = sum_{n=0}^{N-1} x[n] * exp(-2j*pi*k*n / N)        k = 0..N-1

That is: each output bin X[k] is the inner product of the input with a complex
sinusoid at frequency k/N cycles/sample. Bin k corresponds to a frequency of
``k * fs / N`` Hz (for k <= N/2; higher bins are the negative frequencies).

Two ways to read the formula:
  * As N separate dot products (the ``dft_naive`` loop), which is the clearest
    translation of the math but O(N^2) and slow.
  * As one matrix-vector product X = W @ x, where W[k, n] = exp(-2j*pi*k*n/N)
    is the NxN "DFT matrix" (``dft_matrix`` / ``dft``). Same arithmetic, same
    O(N^2) cost, but vectorized so it's actually usable for verification.

For real-time work we abandon all of this and call ``numpy.fft`` (see the
clearly-labeled fast path in ``fft``), which uses an O(N log N) FFT algorithm.
The from-scratch versions stay here, with their test, forever.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "dft_naive",
    "dft_matrix",
    "dft",
    "idft",
    "fft",
    "ifft",
    "window",
    "hann",
    "hamming",
    "blackman",
    "rectangular",
    "fftshift_freqs",
    "psd",
    "analytic_signal",
]


# --------------------------------------------------------------------------- #
# From-scratch DFT
# --------------------------------------------------------------------------- #

def dft_naive(x: np.ndarray) -> np.ndarray:
    """Naive O(N^2) DFT written as an explicit double loop / per-bin dot product.

    This is the most literal translation of the DFT definition. It is slow on
    purpose: clarity over cleverness. Use ``dft`` for anything beyond tiny
    inputs.
    """
    x = np.asarray(x, dtype=np.complex128)
    N = x.shape[0]
    X = np.empty(N, dtype=np.complex128)
    n = np.arange(N)
    for k in range(N):
        # X[k] = <x, e_k> where e_k[n] = exp(-2j*pi*k*n/N).
        twiddle = np.exp(-2j * np.pi * k * n / N)
        X[k] = np.dot(x, twiddle)
    return X


def dft_matrix(N: int) -> np.ndarray:
    """Return the NxN DFT matrix W where W[k, n] = exp(-2j*pi*k*n/N).

    Multiplying this matrix by a signal computes its DFT. Building it explicitly
    makes the "project onto a basis of complex sinusoids" interpretation
    concrete.
    """
    k = np.arange(N).reshape(N, 1)   # row index -> output frequency bin
    n = np.arange(N).reshape(1, N)   # col index -> input sample
    return np.exp(-2j * np.pi * k * n / N)


def dft(x: np.ndarray) -> np.ndarray:
    """Vectorized O(N^2) DFT via the DFT matrix. Hand-rolled, no numpy.fft.

    Mathematically identical to ``dft_naive`` but expressed as a single
    matrix-vector product so it runs fast enough to verify against the FFT on
    real-sized vectors.
    """
    x = np.asarray(x, dtype=np.complex128)
    N = x.shape[0]
    return dft_matrix(N) @ x


def idft(X: np.ndarray) -> np.ndarray:
    """Inverse DFT from scratch.

        x[n] = (1/N) sum_k X[k] * exp(+2j*pi*k*n / N)

    Same matrix as the forward transform but with conjugated twiddles and a 1/N
    normalization. ``idft(dft(x)) == x`` to floating-point tolerance.
    """
    X = np.asarray(X, dtype=np.complex128)
    N = X.shape[0]
    # Conjugate of the forward DFT matrix gives the +2j*pi sign convention.
    W_inv = np.conj(dft_matrix(N)) / N
    return W_inv @ X


# --------------------------------------------------------------------------- #
# Fast path (verified library version) — used by real-time apps
# --------------------------------------------------------------------------- #

def fft(x: np.ndarray) -> np.ndarray:
    """Fast path: numpy's O(N log N) FFT.

    This is the library version we switch to for real-time work *after* the
    from-scratch ``dft`` has been written and verified against it. Kept as a
    thin wrapper so callers (e.g. the waterfall) import from one place.
    """
    return np.fft.fft(x)


def ifft(X: np.ndarray) -> np.ndarray:
    """Fast path inverse FFT (numpy)."""
    return np.fft.ifft(X)


# --------------------------------------------------------------------------- #
# Window functions (hand-rolled)
# --------------------------------------------------------------------------- #
#
# Windows taper the edges of a finite block before the DFT. A raw rectangular
# block has hard discontinuities at its ends, which the DFT interprets as
# broadband energy -> "spectral leakage" that smears a tone across many bins.
# Tapering trades a wider main lobe (worse resolution) for much lower side
# lobes (less leakage). Hann/Hamming/Blackman are different points on that
# trade-off.

def rectangular(N: int) -> np.ndarray:
    """No window (boxcar). Best resolution, worst leakage."""
    return np.ones(N)


def hann(N: int) -> np.ndarray:
    """Hann (raised cosine): w[n] = 0.5 - 0.5*cos(2*pi*n/(N-1)).

    Goes to zero at both ends, so no discontinuity -> ~-31 dB side lobes.
    """
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / (N - 1))


def hamming(N: int) -> np.ndarray:
    """Hamming: w[n] = 0.54 - 0.46*cos(2*pi*n/(N-1)).

    Like Hann but doesn't quite reach zero at the ends; cancels the nearest
    side lobe for a lower peak side lobe (~-43 dB) at the cost of slower
    far-side-lobe roll-off.
    """
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))


def blackman(N: int) -> np.ndarray:
    """Blackman: a 3-term cosine window with very low side lobes (~-58 dB).

        w[n] = 0.42 - 0.5*cos(2*pi*n/(N-1)) + 0.08*cos(4*pi*n/(N-1))
    """
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    return (
        0.42
        - 0.5 * np.cos(2 * np.pi * n / (N - 1))
        + 0.08 * np.cos(4 * np.pi * n / (N - 1))
    )


_WINDOWS = {
    "rect": rectangular,
    "rectangular": rectangular,
    "boxcar": rectangular,
    "hann": hann,
    "hanning": hann,
    "hamming": hamming,
    "blackman": blackman,
}


def window(name: str, N: int) -> np.ndarray:
    """Look up a window by name. Convenience dispatcher used by the apps."""
    key = name.lower()
    if key not in _WINDOWS:
        raise ValueError(
            f"unknown window {name!r}; choose from {sorted(set(_WINDOWS))}"
        )
    return _WINDOWS[key](N)


# --------------------------------------------------------------------------- #
# Spectrum helpers
# --------------------------------------------------------------------------- #

def fftshift_freqs(N: int, fs: float) -> np.ndarray:
    """Frequency axis (Hz) for an fftshift'd complex spectrum, centered at 0.

    For complex baseband, bins run from -fs/2 .. +fs/2. This returns the bin
    centers in the same order ``numpy.fft.fftshift`` would put the spectrum.
    """
    return np.fft.fftshift(np.fft.fftfreq(N, d=1.0 / fs))


def psd(
    x: np.ndarray,
    fs: float,
    window_name: str = "hann",
    use_fft: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density of a complex-baseband block, in dB, fftshift'd.

    Returns ``(freqs_hz, power_db)`` ready to plot. By default uses the fast
    ``fft`` path; pass ``use_fft=False`` to route through the from-scratch
    ``dft`` (slow, but proves the apps would behave identically).
    """
    x = np.asarray(x, dtype=np.complex128)
    N = x.shape[0]
    w = window(window_name, N)
    xw = x * w

    X = fft(xw) if use_fft else dft(xw)

    # Normalize for window power so amplitudes are comparable across windows.
    win_power = np.sum(w**2)
    power = (np.abs(X) ** 2) / (win_power * fs)
    power_db = 10.0 * np.log10(power + 1e-20)

    return fftshift_freqs(N, fs), np.fft.fftshift(power_db)


# --------------------------------------------------------------------------- #
# Analytic signal (Hilbert transform) -- from scratch via the FFT
# --------------------------------------------------------------------------- #

def analytic_signal(x: np.ndarray) -> np.ndarray:
    """Analytic signal of a real sequence, x_a = x + j * Hilbert(x).

    Built from the frequency-domain definition rather than calling
    ``scipy.signal.hilbert`` (which is the reference we pin it against): the
    analytic signal is the one whose spectrum keeps the positive frequencies,
    zeros the negatives, and leaves DC/Nyquist alone. Concretely, take the FFT,
    multiply by

        h[0]      = 1            (DC)
        h[N/2]    = 1            (Nyquist, even N only)
        h[1..N/2-1] = 2          (positive freqs, doubled)
        h[rest]   = 0            (negative freqs, killed)

    and inverse-transform. The result's real part is the original signal and its
    imaginary part is the Hilbert transform (a 90-degree phase shift of every
    component). This is exactly how we'll synthesize single-sideband signals in
    mod.py: the SSB complex baseband of a message m is just analytic_signal(m).
    """
    x = np.asarray(x)
    if np.iscomplexobj(x):
        raise ValueError("analytic_signal expects a real input sequence")
    N = x.shape[0]
    X = np.fft.fft(x)
    h = np.zeros(N)
    if N % 2 == 0:
        h[0] = 1.0
        h[N // 2] = 1.0
        h[1 : N // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (N + 1) // 2] = 2.0
    return np.fft.ifft(X * h)
