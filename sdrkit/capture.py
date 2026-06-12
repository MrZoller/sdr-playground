"""RTL-SDR capture: device wrapper, IQ read/write, and a capture CLI.

Hardware I/O is explicitly *not* one of the lessons, so this module is allowed
to lean on ``pyrtlsdr`` (the librtlsdr binding). What this module owns:

  * opening/configuring the dongle (center freq, sample rate, gain),
  * reading blocks of complex-baseband IQ,
  * a stable on-disk format for captures (``.cf32`` = interleaved float32 I/Q,
    the de-facto interchange format used by GNU Radio / inspectrum / etc.),
  * a ``synthetic`` source so the rest of sdrkit is testable with no dongle.

File format notes
-----------------
``.cf32`` (a.k.a. "complex float32", GNU Radio's ``fc32``) is just I and Q as
little-endian float32, interleaved: I0 Q0 I1 Q1 ... It carries no header, so we
write a sidecar ``<name>.cf32.json`` with center freq / sample rate / gain so a
capture is self-describing. ``.npy`` is also supported for numpy-native workflows.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

__all__ = [
    "CaptureMeta",
    "RtlSdrSource",
    "synthetic_iq",
    "save_cf32",
    "load_cf32",
    "save_npy",
    "load_npy",
    "main",
]


# --------------------------------------------------------------------------- #
# Metadata sidecar
# --------------------------------------------------------------------------- #

@dataclass
class CaptureMeta:
    """Self-describing capture parameters, written next to a .cf32 file."""

    center_freq: float          # Hz
    sample_rate: float          # samples/sec (complex)
    gain: float | str           # dB, or "auto"
    num_samples: int
    timestamp: float            # unix epoch of capture start
    note: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "CaptureMeta":
        return cls(**json.loads(text))


# --------------------------------------------------------------------------- #
# On-disk IQ I/O
# --------------------------------------------------------------------------- #

def _meta_path(path: str) -> str:
    return path + ".json"


def save_cf32(path: str, iq: np.ndarray, meta: CaptureMeta | None = None) -> None:
    """Save complex IQ as interleaved little-endian float32 (.cf32) + sidecar."""
    # Contiguity matters: .view() rejects a strided array (e.g. iq[::2]).
    iq = np.ascontiguousarray(iq, dtype=np.complex64)
    # Interleave I, Q -> [I0, Q0, I1, Q1, ...] as float32.
    interleaved = iq.view(np.float32)  # complex64 viewed as float32 pairs
    interleaved.astype("<f4").tofile(path)
    if meta is not None:
        with open(_meta_path(path), "w") as f:
            f.write(meta.to_json())


def load_cf32(path: str) -> tuple[np.ndarray, CaptureMeta | None]:
    """Load a .cf32 capture (and its sidecar metadata if present)."""
    raw = np.fromfile(path, dtype="<f4")
    if raw.size % 2 != 0:
        raise ValueError(f"{path}: odd number of float32 values, not valid cf32")
    iq = raw.astype(np.float32).view(np.complex64)
    meta = None
    mpath = _meta_path(path)
    if os.path.exists(mpath):
        with open(mpath) as f:
            meta = CaptureMeta.from_json(f.read())
    return iq, meta


def save_npy(path: str, iq: np.ndarray, meta: CaptureMeta | None = None) -> None:
    """Save IQ as a numpy .npy (complex64) + sidecar metadata."""
    np.save(path, np.asarray(iq, dtype=np.complex64))
    if meta is not None:
        with open(_meta_path(path), "w") as f:
            f.write(meta.to_json())


def load_npy(path: str) -> tuple[np.ndarray, CaptureMeta | None]:
    """Load a .npy IQ capture (and sidecar metadata if present)."""
    iq = np.load(path)
    meta = None
    mpath = _meta_path(path)
    if os.path.exists(mpath):
        with open(mpath) as f:
            meta = CaptureMeta.from_json(f.read())
    return iq, meta


# --------------------------------------------------------------------------- #
# Synthetic source (no hardware required)
# --------------------------------------------------------------------------- #

def synthetic_iq(
    num_samples: int,
    sample_rate: float = 2.048e6,
    tones_hz: tuple[float, ...] = (100e3,),
    snr_db: float = 30.0,
    seed: int | None = None,
) -> np.ndarray:
    """Generate complex-baseband IQ with one or more tones plus AWGN.

    Lets us exercise capture I/O, the DFT, and the waterfall with no dongle
    attached -- a tone at +100 kHz should show up as a clean line in the
    spectrum. Useful both as a smoke test and as Stage 0/1 demo data.
    """
    rng = np.random.default_rng(seed)
    n = np.arange(num_samples)
    sig = np.zeros(num_samples, dtype=np.complex128)
    for f in tones_hz:
        sig += np.exp(2j * np.pi * f * n / sample_rate)
    sig /= max(len(tones_hz), 1)

    # Add complex AWGN scaled to the requested SNR.
    sig_power = np.mean(np.abs(sig) ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)
    )
    return (sig + noise).astype(np.complex64)


# --------------------------------------------------------------------------- #
# Hardware source
# --------------------------------------------------------------------------- #

class RtlSdrSource:
    """Thin context-managed wrapper around pyrtlsdr.

    Usage::

        with RtlSdrSource(center_freq=100.3e6, sample_rate=2.048e6, gain=40) as sdr:
            iq = sdr.read(256 * 1024)

    pyrtlsdr is imported lazily so that importing sdrkit (and running the DFT
    tests) never requires the native librtlsdr library to be installed.
    """

    def __init__(
        self,
        center_freq: float,
        sample_rate: float = 2.048e6,
        gain: float | str = "auto",
        freq_correction_ppm: int | None = None,
        device_index: int = 0,
    ):
        self.center_freq = float(center_freq)
        self.sample_rate = float(sample_rate)
        self.gain = gain
        self.freq_correction_ppm = freq_correction_ppm
        self.device_index = device_index
        self._sdr = None

    def open(self) -> "RtlSdrSource":
        try:
            from rtlsdr import RtlSdr
        except ImportError as exc:  # pragma: no cover - hardware path
            raise RuntimeError(
                "pyrtlsdr is not installed. Install with 'pip install pyrtlsdr' "
                "and ensure librtlsdr is present (brew install librtlsdr / "
                "apt install librtlsdr-dev)."
            ) from exc

        sdr = RtlSdr(device_index=self.device_index)
        try:
            sdr.sample_rate = self.sample_rate
            sdr.center_freq = self.center_freq
            if self.freq_correction_ppm is not None:
                sdr.freq_correction = self.freq_correction_ppm
            if self.gain == "auto":
                sdr.gain = "auto"
            else:
                sdr.gain = float(self.gain)
        except Exception:
            # Configuration failed after the USB device was claimed; release it
            # rather than leaving it held until garbage collection.
            sdr.close()
            raise
        self._sdr = sdr
        return self

    def read(self, num_samples: int) -> np.ndarray:
        """Read a block of complex64 IQ. pyrtlsdr already returns complex128."""
        if self._sdr is None:
            raise RuntimeError("device not open; call open() or use as a context manager")
        return np.asarray(self._sdr.read_samples(num_samples), dtype=np.complex64)

    def close(self) -> None:
        if self._sdr is not None:
            self._sdr.close()
            self._sdr = None

    def __enter__(self) -> "RtlSdrSource":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# CLI: sdr-capture --freq --rate --gain --seconds out.cf32
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdr-capture",
        description="Capture IQ from an RTL-SDR (or synthesize it) to a .cf32/.npy file.",
    )
    parser.add_argument("output", help="output path (.cf32 or .npy)")
    parser.add_argument("--freq", type=float, default=100.3e6,
                        help="center frequency in Hz (default 100.3e6)")
    parser.add_argument("--rate", type=float, default=2.048e6,
                        help="sample rate in S/s (default 2.048e6; 2.56 drops on USB2)")
    parser.add_argument("--gain", default="auto",
                        help="gain in dB or 'auto' (default auto)")
    parser.add_argument("--seconds", type=float, default=1.0,
                        help="capture duration in seconds (default 1.0)")
    parser.add_argument("--ppm", type=int, default=None,
                        help="frequency correction in PPM (NESDR SMArt is ~0.5)")
    parser.add_argument("--device", type=int, default=0, help="device index")
    parser.add_argument("--synthetic", action="store_true",
                        help="no hardware: synthesize a tone + noise instead")
    parser.add_argument("--note", default="", help="freeform note stored in metadata")
    args = parser.parse_args(argv)

    gain: float | str = args.gain
    if isinstance(gain, str) and gain != "auto":
        gain = float(gain)

    num_samples = int(round(args.rate * args.seconds))
    # Round up to a multiple of 256 (librtlsdr reads in 256-sample chunks).
    num_samples = ((num_samples + 255) // 256) * 256

    if args.synthetic:
        print(f"[synthetic] generating {num_samples} samples @ {args.rate/1e6:.3f} MS/s")
        iq = synthetic_iq(num_samples, sample_rate=args.rate, tones_hz=(100e3,))
    else:
        print(f"Opening RTL-SDR: freq={args.freq/1e6:.4f} MHz "
              f"rate={args.rate/1e6:.3f} MS/s gain={gain}")
        try:
            with RtlSdrSource(
                center_freq=args.freq,
                sample_rate=args.rate,
                gain=gain,
                freq_correction_ppm=args.ppm,
                device_index=args.device,
            ) as sdr:
                print(f"Reading {num_samples} samples (~{args.seconds:.2f} s)...")
                iq = sdr.read(num_samples)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            print("hint: pass --synthetic to generate test IQ without hardware.",
                  file=sys.stderr)
            return 1

    meta = CaptureMeta(
        center_freq=args.freq,
        sample_rate=args.rate,
        gain=gain,
        num_samples=int(iq.size),
        timestamp=time.time(),
        note=args.note or ("synthetic" if args.synthetic else ""),
    )

    if args.output.endswith(".npy"):
        save_npy(args.output, iq, meta)
    else:
        save_cf32(args.output, iq, meta)

    rms = float(np.sqrt(np.mean(np.abs(iq) ** 2)))
    print(f"Wrote {iq.size} samples to {args.output} (RMS amplitude {rms:.4f})")
    print(f"Metadata: {_meta_path(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
