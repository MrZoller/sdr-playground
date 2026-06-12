"""Tests for the app-layer streaming-audio plumbing (apps/_audio.py).

No hardware and no real sound device: ``QueuedPlayer`` takes the sounddevice
module as an argument, so we hand it a fake whose OutputStream just exposes the
callback for us to pump by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from apps._audio import AGC, QueuedPlayer


# --------------------------------------------------------------------------- #
# AGC
# --------------------------------------------------------------------------- #

def test_agc_limits_peak_without_clipping():
    """A loud block is scaled down to about the target, never above it."""
    agc = AGC(target=0.9)
    tone = np.sin(2 * np.pi * np.arange(1024) / 64).astype(np.float32) * 5.0
    out = agc.process(tone)
    assert np.max(np.abs(out)) <= 0.9 + 1e-3


def test_agc_gain_is_capped():
    """A (near-)silent block can't drive the gain past max_gain, so the stream
    doesn't spike when real signal returns."""
    agc = AGC(target=0.9, max_gain=100.0)
    out = agc.process(np.full(256, 1e-9, dtype=np.float32))
    assert np.max(np.abs(out)) <= 0.9 + 1e-3
    assert agc._gain <= 100.0 + 1e-3


def test_agc_does_not_pump_quiet_block_to_full_scale():
    """The whole point: after a loud block, a quiet block must NOT be yanked up
    to full level the way per-block normalization would. Slow release means its
    gain is still close to the loud block's, so it stays quiet."""
    agc = AGC(target=0.9, release=0.95)
    loud = np.sin(2 * np.pi * np.arange(1024) / 64).astype(np.float32) * 1.0
    quiet = np.sin(2 * np.pi * np.arange(1024) / 64).astype(np.float32) * 0.01
    agc.process(loud)
    out = agc.process(quiet)
    # Per-block normalization would push this to ~0.9; the AGC keeps it tiny.
    assert np.max(np.abs(out)) < 0.1


def test_agc_ramps_gain_without_boundary_step():
    """Gain ramps within a block, so the first sample of a new block continues
    smoothly from the previous block's last gain (no click)."""
    agc = AGC(target=0.9, release=0.95)
    a = np.full(8, 0.5, dtype=np.float32)
    a[0::2] = -0.5  # alternating so DC-removal leaves it intact
    agc.process(a)
    g_prev = agc._gain
    out = agc.process(a)
    # First output sample uses the carried-over gain, not the new block's gain.
    assert out[0] == pytest.approx((a[0] - a.mean()) * g_prev, abs=1e-5)


# --------------------------------------------------------------------------- #
# QueuedPlayer
# --------------------------------------------------------------------------- #

class _FakeStream:
    def __init__(self, **kw):
        self.callback = kw["callback"]

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


class _FakeSD:
    def OutputStream(self, **kw):
        return _FakeStream(**kw)


def _pump(player, frames):
    buf = np.zeros((frames, 1), dtype=np.float32)
    player._stream.callback(buf, frames, None, None)
    return buf[:, 0].copy()


def test_queued_player_reassembles_chunks_across_callbacks():
    """Variable-size queued chunks are reassembled into fixed-size buffers."""
    player = QueuedPlayer(_FakeSD(), samplerate=32_000)
    data = np.arange(1000, dtype=np.float32)
    for chunk in (data[:300], data[300:450], data[450:]):
        player.put(chunk)
    got = np.concatenate([_pump(player, 256) for _ in range(4)])
    assert np.array_equal(got[:1000], data)


def test_queued_player_pads_silence_on_underrun():
    """An empty queue yields silence for that callback, not a block/raise."""
    player = QueuedPlayer(_FakeSD(), samplerate=32_000)
    player.put(np.ones(100, dtype=np.float32))
    out = _pump(player, 256)
    assert np.array_equal(out[:100], np.ones(100, dtype=np.float32))
    assert np.all(out[100:] == 0.0)  # padded


def test_drain_returns_quickly_when_fully_empty():
    player = QueuedPlayer(_FakeSD(), samplerate=32_000)
    import time
    t = time.perf_counter()
    player.drain(poll=0.005, timeout=1.0)
    assert time.perf_counter() - t < 0.1


def test_drain_waits_for_residual_not_just_queue():
    """A chunk pulled into _residual (queue already empty) must still hold off
    drain -- otherwise stop() would truncate the unplayed tail."""
    player = QueuedPlayer(_FakeSD(), samplerate=32_000)
    player._residual = np.ones(500, dtype=np.float32)  # unplayed tail, queue empty
    import time
    t = time.perf_counter()
    player.drain(poll=0.005, timeout=0.05)  # never drains here (no callbacks)
    assert time.perf_counter() - t >= 0.04  # waited rather than returning at once


def test_queued_player_fills_all_channels():
    """With channels=2 every channel must be written: sounddevice leaves the
    buffer contents undefined, so an untouched channel would play garbage."""
    player = QueuedPlayer(_FakeSD(), samplerate=32_000, channels=2)
    player.put(np.arange(100, dtype=np.float32))
    buf = np.full((256, 2), np.nan, dtype=np.float32)
    player._stream.callback(buf, 256, None, None)
    for ch in range(2):
        assert np.array_equal(buf[:100, ch], np.arange(100, dtype=np.float32))
        assert np.all(buf[100:, ch] == 0.0)


def test_wav_recorder_streams_incrementally(tmp_path):
    """Live --wav streams chunks to disk as they arrive (constant memory) and
    tolerates a producer write racing past close()."""
    import wave
    from apps.fm_radio import _WavRecorder

    path = str(tmp_path / "rec.wav")
    rec = _WavRecorder(path, 32_000)
    rec.write(np.full(100, 0.5, dtype=np.float32))
    rec.write(np.full(50, -0.25, dtype=np.float32))
    assert rec.seconds == pytest.approx(150 / 32_000)
    rec.close()
    rec.write(np.ones(10, dtype=np.float32))  # after close: dropped, no crash
    with wave.open(path) as w:
        assert w.getnchannels() == 1 and w.getframerate() == 32_000
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert data.size == 150
    assert data[0] == int(0.5 * 32767)
    assert data[100] == int(-0.25 * 32767)
