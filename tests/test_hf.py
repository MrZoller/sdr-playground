"""Stage 7 scaffold checks.

What's testable without a radio: the upconverter offset math, and AM/SSB
recovery routed through the HF module's demodulate path (a synthesized HF signal
comes back as its tone -- same verified Stage 2 DSP). The WSPR decode is the
hardware-verified step, so we only assert the dial plan and that the decoder
deliberately refuses rather than faking a result.
"""

from __future__ import annotations

import numpy as np
import pytest

from apps import hf_listen
from sdrkit import mod, transforms


# --------------------------------------------------------------------------- #
# Upconverter tuning math
# --------------------------------------------------------------------------- #

def test_upconvert_offset():
    # Receiving 14.0956 MHz WSPR -> dongle at 14.0956 + 125 MHz.
    assert hf_listen.dongle_center_freq(14.0956e6, upconvert=True) == pytest.approx(139.0956e6)


def test_passthrough_no_offset():
    assert hf_listen.dongle_center_freq(100.3e6, upconvert=False) == 100.3e6


def test_tune_plan_fields():
    plan = hf_listen.hf_tune_plan(7.038_6e6, upconvert=True)
    assert plan["dongle_center_hz"] == pytest.approx(132.038_6e6)
    assert plan["upconvert"] is True
    assert "MHz" in plan["note"]


def test_bad_frequency_raises():
    with pytest.raises(ValueError):
        hf_listen.dongle_center_freq(0)


# --------------------------------------------------------------------------- #
# AM / SSB recovery through the HF demod path
# --------------------------------------------------------------------------- #

def _peak_audio_hz(audio, fs):
    freqs, pdb = transforms.psd(audio.astype(complex), fs, window_name="hann")
    return abs(freqs[int(np.argmax(pdb))])


def test_hf_am_recovers_tone():
    fs, audio_rate = 256_000, 8_000
    n = np.arange(int(fs * 0.1))
    msg = np.sin(2 * np.pi * 1000 * n / fs)
    sig = mod.am_modulate(msg, fs, depth=0.7)
    audio, ar = hf_listen.demodulate(sig, fs, mode="am", audio_rate=audio_rate)
    assert ar == audio_rate
    assert abs(_peak_audio_hz(audio[200:-200], audio_rate) - 1000) < 40


@pytest.mark.parametrize("sideband", ["usb", "lsb"])
def test_hf_ssb_recovers_tone(sideband):
    fs, audio_rate = 256_000, 8_000
    n = np.arange(int(fs * 0.1))
    msg = np.sin(2 * np.pi * 1200 * n / fs)
    sig = mod.ssb_modulate(msg, fs, sideband=sideband)
    audio, ar = hf_listen.demodulate(sig, fs, mode="ssb", sideband=sideband,
                                     audio_rate=audio_rate)
    assert abs(_peak_audio_hz(audio[300:-300], audio_rate) - 1200) < 40


def test_demodulate_rejects_non_integer_rate():
    with pytest.raises(ValueError):
        hf_listen.demodulate(np.zeros(1000, dtype=complex), fs=96000,
                             mode="am", audio_rate=44100)


# --------------------------------------------------------------------------- #
# WSPR plan + the pending decoder
# --------------------------------------------------------------------------- #

def test_wspr_dial_frequencies():
    assert hf_listen.wspr_dial("20m") == 14_095_600
    assert hf_listen.wspr_dial("40m") == 7_038_600
    with pytest.raises(ValueError):
        hf_listen.wspr_dial("nope")


def test_wspr_decode_is_pending_not_faked():
    """The WSPR decoder refuses rather than returning a fabricated spot."""
    with pytest.raises(NotImplementedError):
        hf_listen.decode_wspr(np.zeros(1024, dtype=complex), fs=2.048e6)


# --------------------------------------------------------------------------- #
# CLI smoke (synthetic, no hardware)
# --------------------------------------------------------------------------- #

def test_cli_synthetic_ssb_writes_wav(tmp_path):
    wav = str(tmp_path / "hf.wav")
    rc = hf_listen.main(["--synthetic", "--mode", "ssb", "--rate", "256000",
                         "--audio-rate", "8000", "--seconds", "0.1",
                         "--no-audio", "--wav", wav])
    assert rc == 0
    import os
    assert os.path.exists(wav) and os.path.getsize(wav) > 0


def test_cli_wspr_plan_prints(capsys):
    rc = hf_listen.main(["--mode", "wspr", "--band", "30m"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "WSPR 30m" in out and "10.1387" in out
