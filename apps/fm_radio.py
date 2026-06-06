"""Listen to broadcast FM (Stage 2 deliverable).

Pulls IQ from the dongle (or a recorded .cf32, or a synthetic WBFM signal),
runs it through the hand-rolled chain in ``sdrkit.analog``
(discriminator -> decimate -> de-emphasis), and plays the audio with
``sounddevice``. Audio can also be written to a WAV for offline verification
without speakers.

Examples::

    # Live, to the speakers (tune to a strong local station):
    python -m apps.fm_radio --freq 100.3e6 --gain 40

    # Replay a capture made with sdr-capture, write audio to a file:
    python -m apps.fm_radio --file captures/fm.cf32 --wav fm_audio.wav

    # No hardware: synthesize WBFM of a 1 kHz tone and write a WAV:
    python -m apps.fm_radio --synthetic --seconds 2 --wav tone.wav

Default audio rate is 32 kHz because 2.048 MS/s / 32 kHz = 64 exactly (a clean
integer decimation). ``--audio-rate`` must divide the sample rate.
"""

from __future__ import annotations

import argparse
import sys
import wave

import numpy as np

from sdrkit import analog, mod
from sdrkit.capture import RtlSdrSource, load_cf32, load_npy


def _write_wav(path: str, audio: np.ndarray, rate: int) -> None:
    """Write mono 16-bit PCM WAV using only the stdlib (no scipy needed)."""
    pcm = np.clip(audio, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def _demod_file(path: str, audio_rate: int, deemphasis_us: float):
    iq, meta = (load_npy(path) if path.endswith(".npy") else load_cf32(path))
    if meta is None:
        print("warning: no metadata sidecar; assuming fs=2.048e6", file=sys.stderr)
        fs = 2.048e6
    else:
        fs = meta.sample_rate
    audio, ar = analog.fm_demod(iq, fs, audio_rate=audio_rate,
                                deemphasis_us=deemphasis_us)
    return audio, ar


def _demod_synthetic(seconds: float, fs: float, audio_rate: int,
                     deemphasis_us: float):
    n = int(fs * seconds)
    t = np.arange(n)
    # A 1 kHz tone plus a quieter 3 kHz tone, FM'd at broadcast deviation.
    msg = 0.7 * np.sin(2 * np.pi * 1000 * t / fs) + 0.2 * np.sin(2 * np.pi * 3000 * t / fs)
    s = mod.fm_modulate(msg, fs, deviation_hz=75000.0)
    return analog.fm_demod(s, fs, audio_rate=audio_rate, deemphasis_us=deemphasis_us)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fm_radio", description="Demodulate and play broadcast FM.")
    parser.add_argument("--freq", type=float, default=100.3e6, help="station freq (Hz)")
    parser.add_argument("--rate", type=float, default=2.048e6, help="sample rate (S/s)")
    parser.add_argument("--gain", default="auto", help="gain (dB) or 'auto'")
    parser.add_argument("--ppm", type=int, default=None, help="freq correction PPM")
    parser.add_argument("--audio-rate", type=int, default=32_000,
                        help="audio output rate; must divide --rate (default 32000)")
    parser.add_argument("--deemphasis-us", type=float, default=75.0,
                        help="de-emphasis time constant in us (75 Americas, 50 EU, 0 off)")
    parser.add_argument("--seconds", type=float, default=None,
                        help="duration; required for --synthetic, optional cap for live")
    parser.add_argument("--file", default=None, help="replay a .cf32/.npy capture instead of live")
    parser.add_argument("--synthetic", action="store_true", help="synthesize WBFM, no hardware")
    parser.add_argument("--wav", default=None, help="also write demodulated audio to this WAV")
    parser.add_argument("--no-audio", action="store_true", help="don't play; just process (e.g. with --wav)")
    args = parser.parse_args(argv)

    gain: float | str = args.gain
    if isinstance(gain, str) and gain != "auto":
        gain = float(gain)

    # --- offline paths: file replay or synthetic -> (optionally) WAV + playback ---
    if args.file or args.synthetic:
        if args.synthetic:
            seconds = args.seconds or 2.0
            audio, ar = _demod_synthetic(seconds, args.rate, args.audio_rate,
                                         args.deemphasis_us)
        else:
            audio, ar = _demod_file(args.file, args.audio_rate, args.deemphasis_us)
        print(f"Demodulated {audio.size} audio samples @ {ar} Hz "
              f"({audio.size / ar:.2f} s)")
        if args.wav:
            _write_wav(args.wav, audio, ar)
            print(f"Wrote {args.wav}")
        if not args.no_audio:
            _play_blocking(audio, ar)
        return 0

    # --- live: stream from the dongle and play continuously ---
    return _run_live(args, gain)


def _play_blocking(audio: np.ndarray, rate: int) -> None:
    try:
        import sounddevice as sd
    except ImportError:
        print("note: sounddevice not installed; skipping playback "
              "(pip install '.[live]'). Use --wav to save audio.", file=sys.stderr)
        return
    sd.play(audio.astype(np.float32), int(rate))
    sd.wait()


def _run_live(args, gain) -> int:
    try:
        import sounddevice as sd
    except ImportError:
        print("error: sounddevice required for live playback "
              "(pip install '.[live]'). Use --file/--synthetic with --wav instead.",
              file=sys.stderr)
        return 1

    if args.rate % args.audio_rate != 0:
        print(f"error: --rate ({args.rate}) must be a multiple of --audio-rate "
              f"({args.audio_rate}).", file=sys.stderr)
        return 1

    block = 256 * 1024  # ~0.125 s at 2.048 MS/s
    try:
        src = RtlSdrSource(center_freq=args.freq, sample_rate=args.rate,
                           gain=gain, freq_correction_ppm=args.ppm).open()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: use --file or --synthetic to run without a dongle.", file=sys.stderr)
        return 1

    print(f"Tuned to {args.freq/1e6:.3f} MHz @ {args.rate/1e6:.3f} MS/s -> "
          f"{args.audio_rate} Hz audio. Ctrl-C to stop.")
    stream = sd.OutputStream(samplerate=args.audio_rate, channels=1, dtype="float32")
    stream.start()
    samples_played = 0.0
    try:
        while True:
            iq = src.read(block)
            audio, _ = analog.fm_demod(iq, args.rate, audio_rate=args.audio_rate,
                                       deemphasis_us=args.deemphasis_us)
            stream.write(audio.astype(np.float32))
            samples_played += audio.size
            if args.seconds and samples_played / args.audio_rate >= args.seconds:
                break
    except KeyboardInterrupt:
        print("\nstopping.")
    finally:
        stream.stop()
        stream.close()
        src.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
