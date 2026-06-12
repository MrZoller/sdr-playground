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
import threading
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


def _live_producer(dev, player, agc, args, block, stop_event, error,
                   recorder=None):
    """Drive librtlsdr's async read loop: each block -> ``fm_demod`` -> enqueue.

    ``read_samples_async`` streams IQ continuously and hands each block to our
    callback with no gap between blocks -- unlike a sync ``read`` loop, where the
    dongle keeps sampling (and we drop those samples) while we demod, which
    starves the producer below real time. It blocks the calling thread until
    ``cancel_read_async`` is called, so it runs on its own thread and we cancel
    from the callback (on the ``--seconds`` cap) or from the main thread (Ctrl-C).

    A genuine librtlsdr/USB error (e.g. the dongle is unplugged mid-run) is
    recorded in ``error`` so the main thread can exit non-zero; an intentional
    cancel just returns cleanly and leaves ``error`` empty.

    ``recorder``, if given, is a :class:`_WavRecorder` that every queued audio
    chunk is streamed to (for ``--wav``); dropped blocks are excluded so the
    file matches what was (or would have been) played.
    """
    import queue

    produced = 0.0

    def _on_block(samples, _ctx):
        nonlocal produced
        if stop_event.is_set():
            _cancel(dev)
            return
        iq = np.asarray(samples, dtype=np.complex64)
        # normalize=False: stream-wide gain is the AGC's job, not per-block peak
        # normalization (which would pump quiet passages up to full scale).
        audio, _ = analog.fm_demod(iq, args.rate, audio_rate=args.audio_rate,
                                   deemphasis_us=args.deemphasis_us,
                                   normalize=False)
        audio = agc.process(audio)
        # This runs on librtlsdr's USB thread, so don't block it indefinitely: a
        # short wait absorbs scheduling jitter, and a full queue (consumer stalled)
        # drops this block rather than backing up the radio.
        try:
            player.put(audio, timeout=0.25)
        except queue.Full:
            return  # dropped, never played -> don't count it toward --seconds
        if recorder is not None:
            recorder.write(audio)
        produced += audio.size
        if args.seconds and produced / args.audio_rate >= args.seconds:
            stop_event.set()
            _cancel(dev)

    try:
        dev.read_samples_async(_on_block, block)
    except Exception as exc:  # pragma: no cover - hardware path
        error.append(exc)
        print(f"\nlive read failed: {exc}", file=sys.stderr)
    finally:
        stop_event.set()


def _cancel(dev) -> None:
    """Stop the async read loop; safe to call more than once / from any thread."""
    try:
        dev.cancel_read_async()
    except Exception:  # pragma: no cover - already cancelled / not reading
        pass


class _WavRecorder:
    """Stream demodulated audio to a mono 16-bit PCM WAV as it arrives.

    Chunks are written to disk incrementally, so an unbounded live recording
    (Ctrl-C to stop) uses constant memory instead of buffering the whole
    session for one final write. ``write`` runs on the producer thread and
    ``close`` on the main thread, hence the lock; writes after ``close`` are
    dropped (the producer may still be winding down when the file is closed).
    """

    def __init__(self, path: str, rate: int):
        self._w = wave.open(path, "wb")
        self._w.setnchannels(1)
        self._w.setsampwidth(2)
        self._w.setframerate(int(rate))
        self._rate = int(rate)
        self._frames = 0
        self._lock = threading.Lock()
        self._closed = False

    def write(self, audio: np.ndarray) -> None:
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        with self._lock:
            if self._closed:
                return
            self._w.writeframes(pcm.tobytes())
            self._frames += pcm.size

    @property
    def seconds(self) -> float:
        return self._frames / self._rate

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._w.close()


class _NullPlayer:
    """Stands in for QueuedPlayer under ``--no-audio``: accepts and discards
    audio (the ``--wav`` recorder captures chunks separately, so nothing is
    lost by not queueing them)."""

    def put(self, audio, timeout=None) -> None:
        pass

    def prebuffer(self, chunks, **kw) -> None:
        pass

    def start(self) -> None:
        pass

    def drain(self, **kw) -> None:
        pass

    def stop(self) -> None:
        pass


def _run_live(args, gain) -> int:
    import threading

    if args.no_audio and not args.wav:
        print("error: live --no-audio without --wav would just discard the "
              "audio; add --wav FILE to record it.", file=sys.stderr)
        return 1

    sd = None
    if not args.no_audio:
        try:
            import sounddevice as sd
        except ImportError:
            print("error: sounddevice required for live playback "
                  "(pip install '.[live]'). Use --no-audio --wav to record "
                  "without speakers, or --file/--synthetic for offline.",
                  file=sys.stderr)
            return 1

    from apps._audio import AGC, QueuedPlayer

    if args.rate % args.audio_rate != 0:
        print(f"error: --rate ({args.rate}) must be a multiple of --audio-rate "
              f"({args.audio_rate}).", file=sys.stderr)
        return 1

    # ~32 ms of IQ per async block at 2.048 MS/s -- small enough for low latency,
    # large enough that per-block demod overhead stays negligible. The queue, not
    # the block size, buffers against underruns.
    block = 64 * 1024
    try:
        src = RtlSdrSource(center_freq=args.freq, sample_rate=args.rate,
                           gain=gain, freq_correction_ppm=args.ppm).open()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: use --file or --synthetic to run without a dongle.", file=sys.stderr)
        return 1

    # The async read API lives on the underlying pyrtlsdr handle; reach for it
    # here (sdrkit stays untouched -- this is app-layer plumbing).
    dev = src._sdr

    print(f"Tuned to {args.freq/1e6:.3f} MHz @ {args.rate/1e6:.3f} MS/s -> "
          f"{args.audio_rate} Hz audio. Ctrl-C to stop.")

    player = (QueuedPlayer(sd, samplerate=args.audio_rate) if sd is not None
              else _NullPlayer())
    recorder = _WavRecorder(args.wav, args.audio_rate) if args.wav else None
    stop_event = threading.Event()
    error: list[Exception] = []  # populated by the producer on a real read failure
    producer = threading.Thread(
        target=_live_producer,
        args=(dev, player, AGC(), args, block, stop_event, error, recorder),
        daemon=True)
    bounded = bool(args.seconds)  # finite run -> drain trailing audio on stop
    try:
        producer.start()
        # Pre-buffer ~0.5 s before opening the stream so playback can't underrun
        # on startup; bail out of the wait if the producer dies first.
        player.prebuffer(16, ready=producer.is_alive)
        player.start()
        # Wait here; the producer drives the stop_event when it's done/capped.
        while not stop_event.wait(timeout=0.2):
            pass
    except KeyboardInterrupt:
        print("\nstopping.")
        bounded = False  # user wants out now; don't linger draining the queue
    finally:
        stop_event.set()
        _cancel(dev)  # unblock the async read so the producer thread can exit
        producer.join(timeout=2.0)
        if bounded:
            player.drain()
        player.stop()
        src.close()
        if recorder is not None:
            recorder.close()
            print(f"Wrote {args.wav} ({recorder.seconds:.2f} s)")
    # Surface a genuine read failure (unplugged dongle, USB error) as nonzero so
    # scripted/finite runs don't record a partial failure as success.
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())
