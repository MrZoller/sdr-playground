"""HF listening via the Ham It Up upconverter (Stage 7 scaffold).

Stage 7 is the hardware-rich regime: weak signals, real noise, a busy low-SNR
band. The DSP it needs already exists and is verified -- this module is the
*plumbing* that points it at HF:

  * the upconverter offset (the Ham It Up shifts HF up by a 125 MHz IF, so to
    receive an HF frequency f the dongle is tuned to f + 125 MHz),
  * reuse of the Stage 1 waterfall to survey the band,
  * reuse of the Stage 2 AM / SSB demodulators to listen,
  * the WSPR dial-frequency plan and the hooks for a decoder.

What's testable without hardware (and is tested, like the rest of the project):
the offset-tuning math, and AM/SSB recovery routed through this module's
file/synthetic path -- a synthesized HF AM/SSB signal demodulates back to its
tone. What genuinely needs the radio + an antenna is marked pending in
HONESTY.md: a live WSPR decode confirmed against wsprnet.org, and cleanly
resolving an on-air shortwave broadcast. The WSPR *decoder itself* (4-FSK demod +
sync + Fano/FEC) is left as that hardware-verified step rather than faked here.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from sdrkit import analog, mod
from sdrkit.analog import _factorize_decimation  # reuse the stage-2 helper
from apps.fm_radio import _write_wav             # reuse the stdlib WAV writer

# Ham It Up v1.3 upconverter: a 125 MHz crystal shifts HF up into the dongle's
# native VHF tuning range.
UPCONVERTER_IF_HZ = 125_000_000.0

# WSPR is transmitted as USB; these are the standard dial frequencies (Hz). The
# 200 Hz-wide WSPR audio passband sits ~1500 Hz above the dial.
WSPR_DIAL_FREQS_HZ = {
    "2200m": 136_000,
    "630m": 474_200,
    "160m": 1_836_600,
    "80m": 3_568_600,
    "60m": 5_287_200,
    "40m": 7_038_600,
    "30m": 10_138_700,
    "20m": 14_095_600,
    "17m": 18_104_600,
    "15m": 21_094_600,
    "12m": 24_924_600,
    "10m": 28_124_600,
}


# --------------------------------------------------------------------------- #
# Upconverter tuning math
# --------------------------------------------------------------------------- #

def dongle_center_freq(hf_freq_hz: float, upconvert: bool = True) -> float:
    """Dongle tuning frequency to receive an HF frequency through the upconverter.

    In upconvert mode the Ham It Up adds a 125 MHz IF, so the dongle must tune to
    ``hf + 125 MHz``. In passthrough mode (the whole VHF/UHF core ladder) the
    dongle tunes directly to the requested frequency.
    """
    if hf_freq_hz <= 0:
        raise ValueError("frequency must be positive")
    return hf_freq_hz + UPCONVERTER_IF_HZ if upconvert else hf_freq_hz


def hf_tune_plan(hf_freq_hz: float, upconvert: bool = True) -> dict:
    """Human-readable tuning plan (for the CLI and for sanity)."""
    dongle = dongle_center_freq(hf_freq_hz, upconvert)
    return {
        "hf_freq_hz": hf_freq_hz,
        "upconvert": upconvert,
        "dongle_center_hz": dongle,
        "note": (f"tune dongle to {dongle/1e6:.4f} MHz "
                 f"({'upconvert +125 MHz' if upconvert else 'passthrough'})"),
    }


# --------------------------------------------------------------------------- #
# Demodulation (reuses the verified Stage 2 analog kit)
# --------------------------------------------------------------------------- #

def demodulate(iq: np.ndarray, fs: float, mode: str = "am",
               sideband: str = "usb", offset_hz: float = 0.0,
               audio_rate: int = 32_000, bandwidth_hz: float = 2_800.0):
    """Demodulate an HF IQ block to audio. Returns ``(audio, audio_rate)``.

    ``mode`` is ``am`` (envelope) or ``ssb`` (product detector). ``offset_hz``
    tunes within the captured baseband to the signal of interest. This is just a
    thin router over ``sdrkit.analog``; the DSP is the same verified code used
    for VHF broadcast in Stage 2.
    """
    iq = np.asarray(iq)
    if fs % audio_rate != 0:
        raise ValueError(f"fs ({fs}) must be a multiple of audio_rate ({audio_rate})")

    if mode == "am":
        # Envelope detection; optional frequency shift to center the carrier.
        if offset_hz:
            n = np.arange(iq.size)
            iq = iq * np.exp(-2j * np.pi * offset_hz * n / fs)
        audio = analog.am_demod(iq, fs=fs, audio_rate=audio_rate)
    elif mode == "ssb":
        baseband = analog.ssb_demod(iq, fs, carrier_offset_hz=offset_hz,
                                    sideband=sideband, bandwidth_hz=bandwidth_hz)
        factor = int(round(fs / audio_rate))
        audio, _ = analog.decimate_multistage(
            baseband, _factorize_decimation(factor), fs)
    else:
        raise ValueError("mode must be 'am' or 'ssb' (use --mode wspr for the WSPR plan)")

    return analog.normalize_audio(audio), int(audio_rate)


# --------------------------------------------------------------------------- #
# WSPR (decoder is the hardware-verified step -- not faked here)
# --------------------------------------------------------------------------- #

def wspr_dial(band: str) -> float:
    """USB dial frequency (Hz) for a WSPR band like '20m'."""
    if band not in WSPR_DIAL_FREQS_HZ:
        raise ValueError(f"unknown WSPR band {band!r}; "
                         f"choose from {sorted(WSPR_DIAL_FREQS_HZ)}")
    return WSPR_DIAL_FREQS_HZ[band]


def decode_wspr(iq: np.ndarray, fs: float):
    """Placeholder for the WSPR decoder (pending real hardware).

    A real WSPR decode is a multi-stage job -- downconvert the ~1500 Hz audio
    passband, 4-FSK demodulate the 1.4648 baud symbols, find the sync vector,
    and run the convolutional/Fano FEC -- and the project's rule is to verify it
    against ground truth (wsprnet.org). Rather than fake a decode, this raises
    until it can be implemented and confirmed on-air. Use ``--mode ssb`` to
    listen to the WSPR sub-band, or capture IQ for offline decoding in WSJT-X.
    """
    raise NotImplementedError(
        "WSPR decode is the Stage 7 hardware-verified step (see HONESTY.md): "
        "4-FSK demod + sync + FEC, confirmed against wsprnet.org. Listen with "
        "--mode ssb, or capture and decode offline in WSJT-X."
    )


# --------------------------------------------------------------------------- #
# Offline/synthetic helpers (mirrors fm_radio's testable paths)
# --------------------------------------------------------------------------- #

def _demod_file(path, mode, sideband, offset_hz, audio_rate):
    from sdrkit.capture import load_cf32, load_npy
    iq, meta = (load_npy(path) if path.endswith(".npy") else load_cf32(path))
    fs = meta.sample_rate if meta else 2.048e6
    return demodulate(iq, fs, mode=mode, sideband=sideband,
                      offset_hz=offset_hz, audio_rate=audio_rate)


def _synthesize(mode, sideband, fs, audio_rate, seconds):
    """Synthesize an HF-style AM or SSB signal of a tone (no hardware)."""
    n = int(fs * seconds)
    t = np.arange(n)
    msg = 0.7 * np.sin(2 * np.pi * 800 * t / fs) + 0.2 * np.sin(2 * np.pi * 1900 * t / fs)
    if mode == "am":
        sig = mod.am_modulate(msg, fs, depth=0.7)
    else:
        sig = mod.ssb_modulate(msg, fs, sideband=sideband)
    sig = mod.add_awgn(sig, snr_db=20)
    return demodulate(sig, fs, mode=mode, sideband=sideband, audio_rate=audio_rate)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="hf_listen",
        description="HF listening via the Ham It Up upconverter (AM/SSB/WSPR).")
    p.add_argument("--freq", type=float, default=None,
                   help="HF frequency in Hz (real dial freq; the +125 MHz IF is added)")
    p.add_argument("--band", default=None,
                   help="WSPR band (e.g. 20m) instead of --freq, for --mode wspr")
    p.add_argument("--mode", choices=["waterfall", "am", "ssb", "wspr"], default="am")
    p.add_argument("--sideband", choices=["usb", "lsb"], default="usb")
    p.add_argument("--offset", type=float, default=0.0,
                   help="fine offset within the baseband to the signal (Hz)")
    p.add_argument("--rate", type=float, default=2.048e6, help="sample rate (S/s)")
    p.add_argument("--audio-rate", type=int, default=32_000)
    p.add_argument("--gain", default="auto")
    p.add_argument("--passthrough", action="store_true",
                   help="upconverter in passthrough (no +125 MHz offset)")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--file", default=None, help="replay a .cf32/.npy capture")
    p.add_argument("--synthetic", action="store_true", help="synthesize a tone, no hardware")
    p.add_argument("--wav", default=None, help="write demodulated audio to a WAV")
    p.add_argument("--no-audio", action="store_true", help="don't play audio")
    args = p.parse_args(argv)

    upconvert = not args.passthrough

    # --- WSPR: print the tuning plan + the (pending) decode note -------------
    if args.mode == "wspr":
        band = args.band or "20m"
        dial = wspr_dial(band)
        plan = hf_tune_plan(dial, upconvert)
        print(f"WSPR {band}: USB dial {dial/1e6:.4f} MHz -> {plan['note']}")
        if args.file:
            from sdrkit.capture import load_cf32, load_npy
            iq, meta = (load_npy(args.file) if args.file.endswith(".npy")
                        else load_cf32(args.file))
            try:
                spots = decode_wspr(iq, meta.sample_rate if meta else args.rate)
                for s in spots:
                    print(s)
            except NotImplementedError as exc:
                print(f"note: {exc}", file=sys.stderr)
                return 0
        else:
            print("note: live WSPR decode is the pending hardware-verified step; "
                  "listen with --mode ssb or capture for WSJT-X.", file=sys.stderr)
        return 0

    # --- offline paths (file / synthetic): demod -> WAV / playback -----------
    if args.file or args.synthetic:
        if args.synthetic:
            if args.mode == "waterfall":
                print("error: --mode waterfall needs hardware or a capture; "
                      "use am/ssb with --synthetic.", file=sys.stderr)
                return 1
            audio, ar = _synthesize(args.mode, args.sideband, args.rate,
                                    args.audio_rate, args.seconds)
        else:
            audio, ar = _demod_file(args.file, args.mode, args.sideband,
                                    args.offset, args.audio_rate)
        print(f"Demodulated {audio.size} audio samples @ {ar} Hz "
              f"({audio.size/ar:.2f} s, {args.mode}{'/' + args.sideband if args.mode=='ssb' else ''})")
        if args.wav:
            _write_wav(args.wav, audio, ar)
            print(f"Wrote {args.wav}")
        if not args.no_audio:
            _play(audio, ar)
        return 0

    # --- live ---------------------------------------------------------------
    if args.freq is None:
        print("error: --freq is required for live HF (or use --file/--synthetic).",
              file=sys.stderr)
        return 1
    plan = hf_tune_plan(args.freq, upconvert)
    print(plan["note"])

    if args.mode == "waterfall":
        # Survey the band by reusing the Stage 1 waterfall at the dongle freq.
        from apps import waterfall
        return waterfall.main(["--freq", str(plan["dongle_center_hz"]),
                               "--rate", str(args.rate), "--gain", str(args.gain)])

    return _run_live(args, plan)


def _play(audio, rate):
    try:
        import sounddevice as sd
    except ImportError:
        print("note: sounddevice not installed; skipping playback (use --wav).",
              file=sys.stderr)
        return
    sd.play(audio.astype(np.float32), int(rate)); sd.wait()


def _run_live(args, plan) -> int:
    try:
        import sounddevice as sd
        from sdrkit.capture import RtlSdrSource
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    gain = args.gain if args.gain == "auto" else float(args.gain)
    try:
        src = RtlSdrSource(center_freq=plan["dongle_center_hz"], sample_rate=args.rate,
                           gain=gain).open()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: use --file or --synthetic to run without hardware.", file=sys.stderr)
        return 1
    print(f"Listening on {args.freq/1e6:.4f} MHz ({args.mode}). Ctrl-C to stop.")
    stream = sd.OutputStream(samplerate=args.audio_rate, channels=1, dtype="float32")
    stream.start()
    try:
        while True:
            iq = src.read(256 * 1024)
            audio, _ = demodulate(iq, args.rate, mode=args.mode, sideband=args.sideband,
                                  offset_hz=args.offset, audio_rate=args.audio_rate)
            stream.write(audio.astype(np.float32))
    except KeyboardInterrupt:
        print("\nstopping.")
    finally:
        stream.stop(); stream.close(); src.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
