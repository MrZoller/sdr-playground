"""App-layer audio plumbing: a pull-based, non-starving playback queue.

The naive "read a block, demod it, write it to the speaker, repeat" loop is
serial: while the SDR read is blocking (a full block's worth of wall-clock
time) nothing is feeding the audio device, so its buffer underruns and you hear
a gap every iteration. The fix is the classic producer/consumer split:

  * a *producer* (some background thread) reads IQ, demodulates, and ``put``s
    finished audio chunks into a thread-safe queue;
  * the audio device's own *callback* (the consumer) drains that queue to fill
    each output buffer, and if the queue is momentarily empty it emits silence
    for that callback rather than blocking -- so a brief producer stall is a
    short quiet patch, never a dropout or a crash.

This lives in ``apps/`` (not ``sdrkit/``) because it's hardware/UX plumbing, not
DSP. It's deliberately demod-agnostic: it just plays float32 mono chunks, so any
live loop that produces audio can reuse it. ``sounddevice`` is passed in by the
caller (as ``sd``) so it can stay a lazy import at the call site.
"""

from __future__ import annotations

import queue

import numpy as np


class AGC:
    """Smooth automatic gain control for a stream of demod blocks.

    The streaming counterpart to ``fm_demod``'s per-block ``normalize_audio``:
    that re-scales every block to full level on its own, so a near-silent block's
    noise floor gets pulled up to full scale -- the "pumping/breathing" you hear
    on quiet passages. Instead we track a peak estimate that *attacks* instantly
    (so a sudden loud transient never clips) but *releases* slowly (so the gain
    drifts up during quiet stretches rather than snapping).

    Gain change within a block is asymmetric: when the signal gets quieter the
    gain *rises*, and we ramp it up linearly across the block so the level never
    steps at a block boundary; when the signal gets louder the gain *drops*, and
    we apply the lower gain immediately. Ramping a rising gain across a loud block
    would apply the previous (higher) gain to its first samples and overshoot past
    full scale -- snapping down instead keeps every block bounded by ``target``.

    DC is removed per block first -- it's a slowly-varying tuning offset, not
    program audio, so subtracting it introduces no pumping.
    """

    def __init__(self, target: float = 0.9, release: float = 0.95,
                 max_gain: float = 100.0, eps: float = 1e-6):
        self.target = target      # output peak to aim for
        self.release = release    # per-block peak decay (closer to 1 = slower)
        self.max_gain = max_gain  # ceiling so dead air / cold start can't blow up
        self.eps = eps
        self._peak = eps
        self._gain: float | None = None  # last block's end gain, for a seamless ramp

    def process(self, block: np.ndarray) -> np.ndarray:
        block = np.asarray(block, dtype=np.float32)
        if block.size:
            block = block - block.mean()
        pk = float(np.max(np.abs(block))) if block.size else 0.0
        # Instant attack, slow release.
        self._peak = max(pk, self._peak * self.release)
        # Cap the gain: without this, a (near-)silent block sends gain toward
        # target/eps and the next block with signal spikes on the ramp-in.
        gain = min(self.target / max(self._peak, self.eps), self.max_gain)
        if self._gain is None:
            self._gain = gain
        if gain < self._gain:
            # Attack (signal got louder): drop to the lower gain at once so the
            # block can't overshoot ``target``.
            out = block * gain
        else:
            # Release (signal got quieter): ramp the gain up across the block so
            # the level glides rather than stepping at the boundary.
            out = block * np.linspace(self._gain, gain, block.size, dtype=np.float32)
        self._gain = gain
        return out


class QueuedPlayer:
    """Non-starving mono float32 playback backed by a sounddevice callback.

    The producer calls :meth:`put` with audio chunks (any length); the device
    callback reassembles them into fixed-size output buffers, carrying any
    leftover samples across callbacks. The queue is bounded, so :meth:`put`
    blocks once it fills -- that back-pressure paces the producer to real time.

    Usage::

        import sounddevice as sd
        player = QueuedPlayer(sd, samplerate=32_000)
        # ... producer thread calls player.put(audio) ...
        player.prebuffer(3)   # let a little audio accumulate
        player.start()
        # ... when done ...
        player.drain(); player.stop()
    """

    def __init__(self, sd, samplerate: int, channels: int = 1,
                 maxsize: int = 64):
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._residual = np.empty(0, dtype=np.float32)
        self._stream = sd.OutputStream(
            samplerate=samplerate, channels=channels, dtype="float32",
            callback=self._callback)

    def _callback(self, outdata, frames, time_info, status) -> None:
        # Pull from residual + queue until we have enough for this buffer.
        out = self._residual
        while out.size < frames:
            try:
                out = np.concatenate([out, self._q.get_nowait()])
            except queue.Empty:
                break
        # The mono signal is fanned out to every channel: sounddevice leaves the
        # buffer's prior contents undefined, so all channels must be written.
        if out.size >= frames:
            outdata[:, :] = out[:frames, None]
            self._residual = out[frames:]
        else:
            # Underrun: play what we have, pad the rest with silence.
            outdata[:out.size, :] = out[:, None]
            outdata[out.size:, :] = 0.0
            self._residual = np.empty(0, dtype=np.float32)

    # -- producer side ------------------------------------------------------ #

    def put(self, audio: np.ndarray, timeout: float | None = None) -> None:
        """Enqueue an audio chunk. Blocks (up to ``timeout``) if the queue is
        full, raising :class:`queue.Full` on timeout -- let the producer poll a
        stop flag between attempts so shutdown can't deadlock on a full queue.
        """
        self._q.put(np.asarray(audio, dtype=np.float32), timeout=timeout)

    def qsize(self) -> int:
        return self._q.qsize()

    # -- consumer / lifecycle ---------------------------------------------- #

    def prebuffer(self, chunks: int, poll: float = 0.01,
                  ready=lambda: True) -> None:
        """Wait until ``chunks`` are queued before playback starts, so we don't
        underrun immediately. ``ready`` is polled too (e.g. "is the producer
        still alive?") so we give up if no more audio is coming.
        """
        import time
        while self._q.qsize() < chunks and ready():
            time.sleep(poll)

    def drain(self, poll: float = 0.01, timeout: float = 5.0) -> None:
        """Block until every queued *and* buffered sample has been played (used
        on a clean, bounded stop so trailing audio isn't cut off). Bounded by
        ``timeout`` seconds.

        Waiting on ``_q`` alone isn't enough: the callback pulls the last chunk
        out of the queue (``qsize()`` -> 0) but keeps its unplayed remainder in
        ``_residual`` across several callbacks, so we wait for both to clear. The
        following ``stop()`` (PortAudio ``Pa_StopStream``) then lets the device's
        own buffer finish playing out.
        """
        import time
        waited = 0.0
        while (self._q.qsize() > 0 or self._residual.size > 0) and waited < timeout:
            time.sleep(poll)
            waited += poll

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()
