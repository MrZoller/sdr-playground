"""Datasets for the modulation classifier (Stage 5).

Two sources, one interface:

  * ``SyntheticModulationDataset`` -- generates labeled IQ frames on demand from
    the project's *own* verified ``sdrkit.mod`` synthesizers. This is the nice
    closed loop the project is built around: the modulators written and verified
    in Stages 2-4 become the training data for the capstone classifier, so the
    "data pipeline" is hand-rolled and trustworthy end to end.
  * ``load_radioml`` -- loader for the DeepSig RadioML 2016.10a benchmark (the
    classic (mod, snr) -> (N, 2, 128) pickle), so the model can also be trained
    and evaluated against an external reference dataset.

Frames are returned as float32 tensors of shape (2, N): row 0 is I, row 1 is Q,
each frame normalized to unit average power (matching RadioML's convention).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np

# Classes we can synthesize from sdrkit.mod, named to line up with RadioML where
# possible (digital PSK/QAM + analog AM-DSB / AM-SSB / WBFM).
SYNTH_CLASSES = ["BPSK", "QPSK", "QAM16", "AM-DSB", "AM-SSB", "WBFM"]

FRAME_LEN = 128          # samples per frame (RadioML uses 128)
_SPS = 8                 # samples/symbol for the digital schemes
_FS = 200_000.0          # nominal sample rate for the analog message synthesis


def _normalize_power(x: np.ndarray) -> np.ndarray:
    """Scale a complex frame to unit average power (preserves SNR)."""
    p = np.sqrt(np.mean(np.abs(x) ** 2))
    return x / (p + 1e-12)


def _random_message(n: int, rng: np.random.Generator) -> np.ndarray:
    """A band-limited real 'audio' message for the analog modulators."""
    # Sum of a few random low-frequency tones -> smooth, normalized to ~[-1, 1].
    t = np.arange(n) / _FS
    msg = np.zeros(n)
    for _ in range(rng.integers(2, 5)):
        f = rng.uniform(500, 8000)
        msg += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    return msg / (np.max(np.abs(msg)) + 1e-12)


def make_frame(cls: str, snr_db: float, rng: np.random.Generator,
               n: int = FRAME_LEN) -> np.ndarray:
    """Synthesize one complex-baseband frame of class ``cls`` at ``snr_db``.

    Uses the verified sdrkit modulators, extracts a clean interior window of
    ``n`` samples, adds complex AWGN at the requested SNR, then normalizes.
    """
    # Imported lazily so importing this module doesn't require the full kit.
    from sdrkit import mod

    if cls in ("BPSK", "QPSK", "QAM16"):
        bits_per = {"BPSK": 1, "QPSK": 2, "QAM16": 4}[cls]
        nsym = n // _SPS + 16                       # extra symbols for the window
        bits = rng.integers(0, 2, nsym * bits_per).astype(np.uint8)
        modf = {"BPSK": mod.bpsk_modulate, "QPSK": mod.qpsk_modulate,
                "QAM16": mod.qam16_modulate}[cls]
        sig = modf(bits, sps=_SPS)
    elif cls == "AM-DSB":
        sig = mod.am_modulate(_random_message(n + 256, rng), _FS, depth=0.8)
    elif cls == "AM-SSB":
        sig = mod.ssb_modulate(_random_message(n + 256, rng), _FS, sideband="usb")
    elif cls == "WBFM":
        sig = mod.fm_modulate(_random_message(n + 256, rng), _FS, deviation_hz=50_000.0)
    else:
        raise ValueError(f"unknown synthetic class {cls!r}")

    sig = np.asarray(sig, dtype=np.complex128)
    # Take an interior window, away from filter edge transients.
    start = (sig.size - n) // 2
    frame = sig[start:start + n]
    frame = mod.add_awgn(frame, snr_db, seed=int(rng.integers(0, 2**31)))
    return _normalize_power(np.asarray(frame, dtype=np.complex128))


def _to_iq_rows(frame: np.ndarray) -> np.ndarray:
    """Complex frame -> (2, N) float32 array [I; Q]."""
    return np.stack([frame.real, frame.imag]).astype(np.float32)


@dataclass
class _Example:
    iq: np.ndarray   # (2, N) float32
    label: int       # class index
    snr_db: float


class SyntheticModulationDataset:
    """A torch Dataset of synthetic IQ frames from sdrkit.mod.

    Precomputes ``frames_per_class`` frames for each class, each at an SNR drawn
    uniformly from ``snr_range`` (and remembered, so eval can slice by SNR).
    """

    def __init__(self, classes: list[str] | None = None,
                 frames_per_class: int = 500,
                 snr_range: tuple[float, float] = (-6.0, 18.0),
                 n: int = FRAME_LEN, seed: int = 0):
        self.classes = list(classes) if classes else list(SYNTH_CLASSES)
        self.n = n
        rng = np.random.default_rng(seed)
        self._items: list[_Example] = []
        for label, cls in enumerate(self.classes):
            for _ in range(frames_per_class):
                snr = float(rng.uniform(*snr_range))
                frame = make_frame(cls, snr, rng, n=n)
                self._items.append(_Example(_to_iq_rows(frame), label, snr))
        # Shuffle so batches mix classes/SNRs.
        rng.shuffle(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int):
        import torch
        ex = self._items[i]
        return torch.from_numpy(ex.iq), ex.label

    def snrs(self) -> np.ndarray:
        return np.array([e.snr_db for e in self._items])

    def labels(self) -> np.ndarray:
        return np.array([e.label for e in self._items])


# --------------------------------------------------------------------------- #
# RadioML 2016.10a loader
# --------------------------------------------------------------------------- #

def load_radioml(path: str):
    """Load the DeepSig RadioML 2016.10a pickle.

    Returns ``(frames, labels, snrs, classes)`` where frames is (M, 2, 128)
    float32, labels is (M,) int, snrs is (M,) int, and classes is the sorted
    list of modulation names. The file is a dict keyed by ``(mod, snr)``.
    """
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    mods = sorted({k[0] for k in data.keys()})
    cls_index = {m: i for i, m in enumerate(mods)}
    frames, labels, snrs = [], [], []
    for (m, snr), arr in data.items():
        arr = np.asarray(arr, dtype=np.float32)   # (n, 2, 128)
        frames.append(arr)
        labels.append(np.full(arr.shape[0], cls_index[m], dtype=np.int64))
        snrs.append(np.full(arr.shape[0], int(snr), dtype=np.int64))
    return (np.concatenate(frames), np.concatenate(labels),
            np.concatenate(snrs), mods)


class ArrayIQDataset:
    """A torch Dataset wrapping preloaded (M, 2, N) frames + labels (+ SNRs).

    Used for RadioML (or any precomputed array source) so train.py / eval.py can
    treat it the same as the synthetic dataset.
    """

    def __init__(self, frames: np.ndarray, labels: np.ndarray,
                 snrs: np.ndarray | None = None):
        self.frames = np.asarray(frames, dtype=np.float32)
        self._labels = np.asarray(labels, dtype=np.int64)
        self._snrs = None if snrs is None else np.asarray(snrs)

    def __len__(self) -> int:
        return self.frames.shape[0]

    def __getitem__(self, i: int):
        import torch
        return torch.from_numpy(self.frames[i]), int(self._labels[i])

    def labels(self) -> np.ndarray:
        return self._labels

    def snrs(self) -> np.ndarray:
        return self._snrs
