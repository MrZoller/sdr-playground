"""Pin the from-scratch DFT and windows against trusted references.

This is the project's "one rule" in code form: the hand-rolled DFT must match
``numpy.fft`` to floating-point tolerance, every time. If this test ever fails,
the from-scratch math is wrong -- not numpy.

Measured agreement is logged in HONESTY.md; ``test_dft_agreement_is_logged``
captures the worst-case error these tests actually see so that number stays
honest.
"""

from __future__ import annotations

import numpy as np
import pytest

from sdrkit import transforms
from sdrkit.metrics import max_abs_error, rel_error

# Tolerance for DFT-vs-FFT. Both accumulate O(N) floating-point error; for the
# sizes here, double-precision agreement lands comfortably under 1e-9.
ATOL = 1e-9
RTOL = 1e-9


def _random_complex(n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 16, 17, 64, 100, 256, 512])
def test_dft_matches_numpy_fft(n):
    """Vectorized matrix DFT == numpy.fft.fft on random complex vectors."""
    x = _random_complex(n, seed=n)
    assert np.allclose(transforms.dft(x), np.fft.fft(x), atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("n", [1, 2, 8, 16, 31, 64])
def test_dft_naive_matches_numpy_fft(n):
    """The literal double-loop DFT also matches numpy (slow path, small sizes)."""
    x = _random_complex(n, seed=1000 + n)
    assert np.allclose(transforms.dft_naive(x), np.fft.fft(x), atol=ATOL, rtol=RTOL)


def test_dft_naive_equals_matrix_dft():
    """The two from-scratch implementations agree with each other."""
    x = _random_complex(64, seed=7)
    assert np.allclose(transforms.dft_naive(x), transforms.dft(x), atol=ATOL, rtol=RTOL)


def test_dft_on_real_signal():
    """Real (not just random) input: a tone lands in the expected single bin."""
    n = 256
    k0 = 20  # exactly k0 cycles over the window -> energy only in bins k0, n-k0
    t = np.arange(n)
    x = np.exp(2j * np.pi * k0 * t / n)
    X = transforms.dft(x)
    peak_bin = int(np.argmax(np.abs(X)))
    assert peak_bin == k0
    # All other bins should be ~zero.
    mask = np.ones(n, dtype=bool)
    mask[k0] = False
    assert np.max(np.abs(X[mask])) < 1e-9


@pytest.mark.parametrize("n", [2, 8, 16, 17, 64, 256])
def test_idft_inverts_dft(n):
    """idft(dft(x)) == x to tolerance (round-trip)."""
    x = _random_complex(n, seed=2000 + n)
    assert np.allclose(transforms.idft(transforms.dft(x)), x, atol=ATOL, rtol=RTOL)


def test_idft_matches_numpy_ifft():
    """From-scratch inverse DFT == numpy.fft.ifft."""
    X = _random_complex(128, seed=3)
    assert np.allclose(transforms.idft(X), np.fft.ifft(X), atol=ATOL, rtol=RTOL)


def test_dft_matrix_is_symmetric():
    """W[k,n] == W[n,k] -- the DFT matrix is symmetric by construction."""
    W = transforms.dft_matrix(32)
    assert np.allclose(W, W.T)


# --------------------------------------------------------------------------- #
# Windows
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", ["hann", "hamming", "blackman", "rect"])
def test_window_shape_and_symmetry(name):
    w = transforms.window(name, 64)
    assert w.shape == (64,)
    # Windows are symmetric about their center.
    assert np.allclose(w, w[::-1])


def test_hann_endpoints_are_zero():
    """Hann reaches exactly zero at both ends (that's what kills leakage)."""
    w = transforms.hann(128)
    assert abs(w[0]) < 1e-12
    assert abs(w[-1]) < 1e-12


def test_windows_match_numpy():
    """Sanity-check our window math against numpy's implementations."""
    n = 128
    assert np.allclose(transforms.hann(n), np.hanning(n), atol=1e-12)
    assert np.allclose(transforms.hamming(n), np.hamming(n), atol=1e-12)
    assert np.allclose(transforms.blackman(n), np.blackman(n), atol=1e-12)


def test_unknown_window_raises():
    with pytest.raises(ValueError):
        transforms.window("nope", 16)


# --------------------------------------------------------------------------- #
# Agreement number for HONESTY.md
# --------------------------------------------------------------------------- #

def test_dft_agreement_is_logged(capsys):
    """Print the worst-case DFT-vs-FFT error so HONESTY.md can quote it."""
    worst_abs = 0.0
    worst_rel = 0.0
    for n in [16, 64, 100, 256, 512, 1024]:
        x = _random_complex(n, seed=n)
        ref = np.fft.fft(x)
        worst_abs = max(worst_abs, max_abs_error(transforms.dft(x), ref))
        worst_rel = max(worst_rel, rel_error(transforms.dft(x), ref))
    with capsys.disabled():
        print(f"\n[HONESTY] dft vs numpy.fft: "
              f"max_abs_error={worst_abs:.3e}  rel_error={worst_rel:.3e}")
    assert worst_abs < ATOL
