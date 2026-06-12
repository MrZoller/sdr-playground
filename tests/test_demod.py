"""Pin the Stage 2 analog DSP against references.

Per the one rule, every from-scratch routine gets checked against something
trusted:
  * analytic signal  -> scipy.signal.hilbert
  * FIR filter        -> hand-written convolution
  * de-emphasis IIR   -> scipy.signal.lfilter with equivalent coefficients
  * decimation        -> anti-alias property (passes low tone, rejects high)
  * FM/AM/SSB demod   -> round-trip against the modulators in mod.py
"""

from __future__ import annotations

import numpy as np
import pytest

from sdrkit import analog, mod, transforms

scipy_signal = pytest.importorskip("scipy.signal")


# --------------------------------------------------------------------------- #
# Analytic signal (Hilbert)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("n", [64, 128, 129, 256, 257])
def test_analytic_signal_matches_scipy_hilbert(n):
    rng = np.random.default_rng(n)
    x = rng.standard_normal(n)
    assert np.allclose(transforms.analytic_signal(x),
                       scipy_signal.hilbert(x), atol=1e-9)


def test_analytic_real_part_is_original():
    x = np.cos(2 * np.pi * 5 * np.arange(256) / 256)
    xa = transforms.analytic_signal(x)
    assert np.allclose(np.real(xa), x, atol=1e-9)


def test_analytic_rejects_complex_input():
    with pytest.raises(ValueError):
        transforms.analytic_signal(np.ones(8, dtype=complex))


# --------------------------------------------------------------------------- #
# FIR filtering + decimation
# --------------------------------------------------------------------------- #

def test_fir_filter_matches_manual_convolution():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(200)
    taps = analog.lowpass_taps(0.1 * 1000, fs=1000, numtaps=21)
    # 'same' convolution by hand for comparison.
    full = np.convolve(x, taps, mode="full")
    start = (taps.size - 1) // 2
    manual_same = full[start:start + x.size]
    assert np.allclose(analog.fir_filter(x, taps), manual_same, atol=1e-12)


def test_fir_filter_preserves_length_for_short_input():
    """Output length == input length even when the input is shorter than taps."""
    taps = analog.lowpass_taps(1000, fs=48000, numtaps=129)
    for n in (1, 10, 64, 128, 200):
        x = np.random.default_rng(n).standard_normal(n)
        assert analog.fir_filter(x, taps).size == n


def test_lowpass_has_unity_dc_gain():
    taps = analog.lowpass_taps(1000, fs=48000, numtaps=65)
    assert abs(np.sum(taps) - 1.0) < 1e-12  # DC gain == sum of taps


def test_lowpass_attenuates_above_cutoff():
    fs = 48000
    taps = analog.lowpass_taps(2000, fs=fs, numtaps=129)
    n = np.arange(4096)
    lo = np.cos(2 * np.pi * 500 * n / fs)    # in band
    hi = np.cos(2 * np.pi * 12000 * n / fs)  # well above cutoff
    lo_out = analog.fir_filter(lo, taps)
    hi_out = analog.fir_filter(hi, taps)
    # Compare steady-state power away from the edges.
    sl = slice(500, -500)
    assert np.std(hi_out[sl]) < 0.05 * np.std(lo_out[sl])


def test_decimate_preserves_low_tone_rejects_high():
    fs = 48000
    n = np.arange(48000)
    low = np.cos(2 * np.pi * 1000 * n / fs)       # survives 4x decimation
    high = np.cos(2 * np.pi * 20000 * n / fs)     # above new Nyquist (6 kHz)
    low_d = analog.decimate(low, 4, fs)
    high_d = analog.decimate(high, 4, fs)
    sl = slice(200, -200)
    assert np.std(low_d[sl]) > 0.5            # passed through
    assert np.std(high_d[sl]) < 0.05          # aliasing suppressed


def test_decimate_multistage_length_and_rate():
    fs = 256000
    x = np.random.default_rng(1).standard_normal(256000)
    out, new_fs = analog.decimate_multistage(x, [8, 4], fs)
    assert new_fs == fs / 32
    assert abs(out.size - x.size // 32) <= 1


# --------------------------------------------------------------------------- #
# FM
# --------------------------------------------------------------------------- #

def test_fm_discriminator_matches_unwrapped_phase_diff():
    """The product-angle discriminator == difference of unwrapped phase."""
    rng = np.random.default_rng(2)
    x = np.exp(1j * np.cumsum(0.1 * rng.standard_normal(500)))
    disc = analog.fm_discriminator(x)
    ref = np.diff(np.unwrap(np.angle(x)))
    assert np.allclose(disc, ref, atol=1e-9)


def test_fm_roundtrip_recovers_message():
    """Modulate a known message, discriminate, recover it to tolerance."""
    fs = 256000
    dev = 5000.0
    n = np.arange(4000)
    msg = 0.8 * np.sin(2 * np.pi * 1000 * n / fs)
    s = mod.fm_modulate(msg, fs, deviation_hz=dev)
    disc = analog.fm_discriminator(s)
    recovered = disc * fs / (2 * np.pi * dev)
    # disc[i] corresponds to msg[i+1]; check the interior.
    assert np.allclose(recovered[10:-10], msg[11:-10], atol=1e-4)


def test_fm_demod_full_chain_recovers_audio_tone():
    """End-to-end WBFM chain yields an audio tone at the message frequency."""
    fs = 256000
    audio_rate = 8000
    n = np.arange(fs)  # 1 second
    f_msg = 1200.0
    msg = 0.7 * np.sin(2 * np.pi * f_msg * n / fs)
    s = mod.fm_modulate(msg, fs, deviation_hz=50000.0)
    audio, ar = analog.fm_demod(s, fs, audio_rate=audio_rate, deemphasis_us=0.0)
    assert ar == audio_rate
    # Dominant spectral peak of the audio should be ~f_msg.
    freqs, pdb = transforms.psd(audio.astype(complex), audio_rate, window_name="hann")
    peak_hz = abs(freqs[int(np.argmax(pdb))])
    assert abs(peak_hz - f_msg) < 50.0


def test_fm_demod_normalize_flag():
    """normalize=True peak-scales to 0.9; normalize=False leaves the raw level
    (streaming callers do their own gain control) -- but the audio is otherwise
    identical (same shape, just a scale factor)."""
    fs = 256000
    audio_rate = 8000
    n = np.arange(fs)
    msg = 0.7 * np.sin(2 * np.pi * 1200 * n / fs)
    s = mod.fm_modulate(msg, fs, deviation_hz=50000.0)
    norm, _ = analog.fm_demod(s, fs, audio_rate=audio_rate, deemphasis_us=0.0)
    raw, _ = analog.fm_demod(s, fs, audio_rate=audio_rate, deemphasis_us=0.0,
                             normalize=False)
    # Normalized output is peak-limited to 0.9; raw is not forced there.
    assert np.max(np.abs(norm)) == pytest.approx(0.9, abs=1e-6)
    # Same waveform up to a constant gain (and DC), so correlation is ~perfect.
    a = norm - norm.mean()
    b = raw - raw.mean()
    corr = float(np.mean(a * b) / (np.std(a) * np.std(b)))
    assert corr > 0.999


# --------------------------------------------------------------------------- #
# AM
# --------------------------------------------------------------------------- #

def test_am_roundtrip_recovers_message():
    fs = 96000
    n = np.arange(8000)
    msg = np.sin(2 * np.pi * 800 * n / fs)
    depth = 0.6
    s = mod.am_modulate(msg, fs, depth=depth)
    rec = analog.am_demod(s)
    # Envelope detector recovers depth*msg (mean removed). Correlate to confirm.
    rec_norm = rec / np.std(rec)
    msg_norm = (msg - msg.mean()) / np.std(msg)
    corr = float(np.mean(rec_norm * msg_norm))
    assert corr > 0.99


def test_am_demod_rejects_non_integer_decimation():
    """A non-dividing audio rate raises rather than silently changing the rate."""
    iq = mod.am_modulate(np.zeros(1000), fs=96000, depth=0.5)
    with pytest.raises(ValueError):
        analog.am_demod(iq, fs=96000, audio_rate=44100)


def test_am_demod_integer_decimation_ok():
    iq = mod.am_modulate(np.zeros(9600), fs=96000, depth=0.5)
    out = analog.am_demod(iq, fs=96000, audio_rate=32000)  # 3x, integer
    assert abs(out.size - 9600 // 3) <= 1


# --------------------------------------------------------------------------- #
# SSB
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("sideband", ["usb", "lsb"])
def test_ssb_roundtrip_recovers_tone(sideband):
    fs = 48000
    n = np.arange(8000)
    f_msg = 1500.0
    msg = np.sin(2 * np.pi * f_msg * n / fs)
    s = mod.ssb_modulate(msg, fs, sideband=sideband)
    rec = analog.ssb_demod(s, fs, carrier_offset_hz=0.0, sideband=sideband,
                           bandwidth_hz=3000.0)
    sl = slice(200, -200)
    freqs, pdb = transforms.psd(rec[sl].astype(complex), fs, window_name="hann")
    peak_hz = abs(freqs[int(np.argmax(pdb))])
    assert abs(peak_hz - f_msg) < 30.0


@pytest.mark.parametrize("wanted", ["usb", "lsb"])
def test_ssb_demod_rejects_opposite_sideband(wanted):
    """Selecting USB must reject an LSB interferer on the same carrier (and
    vice versa). A symmetric real lowpass would pass both sidebands and fold
    the interferer straight into the audio -- the one-sided complex filter is
    what makes it actual sideband selection."""
    fs = 48000
    n = np.arange(8000)
    f_want, f_interf = 700.0, 1500.0
    other = "lsb" if wanted == "usb" else "usb"
    s = (mod.ssb_modulate(np.sin(2 * np.pi * f_want * n / fs), fs, sideband=wanted)
         + mod.ssb_modulate(np.sin(2 * np.pi * f_interf * n / fs), fs, sideband=other))
    rec = analog.ssb_demod(s, fs, sideband=wanted, bandwidth_hz=3000.0)
    sl = slice(200, -200)
    freqs, pdb = transforms.psd(rec[sl].astype(complex), fs, window_name="hann")

    def power_db_at(f):
        return pdb[int(np.argmin(np.abs(freqs - f)))]

    assert power_db_at(f_want) - power_db_at(f_interf) > 20.0


def test_ssb_with_carrier_offset():
    """SSB placed off DC is recovered after the product detector mixes it down."""
    fs = 48000
    n = np.arange(8000)
    f_msg = 1000.0
    msg = np.sin(2 * np.pi * f_msg * n / fs)
    offset = 5000.0
    s = mod.ssb_modulate(msg, fs, sideband="usb", carrier_offset_hz=offset)
    rec = analog.ssb_demod(s, fs, carrier_offset_hz=offset, sideband="usb")
    sl = slice(300, -300)
    freqs, pdb = transforms.psd(rec[sl].astype(complex), fs, window_name="hann")
    peak_hz = abs(freqs[int(np.argmax(pdb))])
    assert abs(peak_hz - f_msg) < 30.0


# --------------------------------------------------------------------------- #
# De-emphasis
# --------------------------------------------------------------------------- #

def test_deemphasis_matches_scipy_lfilter():
    fs = 32000
    tau_us = 75.0
    rng = np.random.default_rng(3)
    x = rng.standard_normal(2000)
    out = analog.deemphasis(x, fs, tau_us)
    # Equivalent one-pole: y[n] = a*x[n] + (1-a)*y[n-1].
    dt = 1.0 / fs
    tau = tau_us * 1e-6
    a = dt / (tau + dt)
    ref = scipy_signal.lfilter([a], [1.0, -(1.0 - a)], x)
    assert np.allclose(out, ref, atol=1e-9)


def test_deemphasis_disabled_is_passthrough():
    x = np.arange(10.0)
    assert np.array_equal(analog.deemphasis(x, 32000, tau_us=0.0), x)


def test_normalize_audio_peaks_at_target():
    x = np.array([0.0, 1.0, -2.0, 0.5])
    out = analog.normalize_audio(x, peak=0.9)
    assert abs(np.max(np.abs(out)) - 0.9) < 1e-12
    assert abs(np.mean(out)) < 1e-12  # DC removed
