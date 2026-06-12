"""Compression-based modulation classifier + race vs the CNN (Stage 6).

The research thread: how far does "compression as similarity" get on RF signals
compared with a learned model? This builds a nearest-neighbor classifier whose
distance is the Normalized Compression Distance (``sdrkit.metrics.ncd``) over
quantized IQ frames -- no training, no features, just a general-purpose
compressor -- and races it against the Stage 5 CNN on the same synthetic data
and SNR sweep.

This module is deliberately torch-free (numpy + stdlib compressors + sdrkit);
torch is only touched if you point ``--cnn-checkpoint`` at a trained model to
include it in the race.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from sdrkit.metrics import compressed_size, ncd
from ml.datasets import SYNTH_CLASSES, make_frame


def frame_to_bytes(frame: np.ndarray, scale: float = 32.0) -> bytes:
    """Quantize a unit-power complex frame to interleaved int8 I/Q bytes.

    The compressor works on bytes, so we map each axis to the int8 range. The
    structure the compressor then exploits -- a few discrete levels for digital
    schemes, smoother trajectories for analog -- is exactly what makes NCD
    informative about modulation type.
    """
    frame = np.asarray(frame)
    iq = np.empty(frame.size * 2, dtype=np.float64)
    iq[0::2] = frame.real
    iq[1::2] = frame.imag
    q = np.clip(np.round(iq * scale), -127, 127).astype(np.int8)
    return q.tobytes()


def _knn_vote(nn_labels: np.ndarray) -> int:
    """Majority vote over distance-ordered neighbor labels; ties go to the nearest.

    ``np.bincount(...).argmax()`` alone would resolve every tied vote to the
    lowest class index -- with k=3 and six classes, each 1-1-1 disagreement
    (common at low SNR) would be silently scored as class 0 (BPSK), biasing
    the accuracy-vs-SNR race. Falling back to the closest neighbor among the
    tied classes keeps tie-breaking distance-based.
    """
    counts = np.bincount(nn_labels)
    best = np.flatnonzero(counts == counts.max())
    if best.size == 1:
        return int(best[0])
    return int(next(l for l in nn_labels if l in best))


class NCDClassifier:
    """k-nearest-neighbor classifier under Normalized Compression Distance."""

    def __init__(self, k: int = 1, compressor: str = "zlib"):
        self.k = k
        self.compressor = compressor
        self._ref_bytes: list[bytes] = []
        self._ref_csize: list[int] = []
        self._ref_labels = np.array([], dtype=int)

    def fit(self, frames, labels) -> "NCDClassifier":
        """Memorize reference frames (no training -- it's instance-based)."""
        self._ref_bytes = [frame_to_bytes(f) for f in frames]
        self._ref_csize = [compressed_size(b, self.compressor) for b in self._ref_bytes]
        self._ref_labels = np.asarray(labels)
        return self

    def predict(self, frames) -> np.ndarray:
        preds = np.empty(len(frames), dtype=int)
        for j, f in enumerate(frames):
            tb = frame_to_bytes(f)
            ct = compressed_size(tb, self.compressor)
            dists = np.empty(len(self._ref_bytes))
            for i, (rb, cr) in enumerate(zip(self._ref_bytes, self._ref_csize)):
                cab = compressed_size(tb + rb, self.compressor)
                dists[i] = (cab - min(ct, cr)) / max(ct, cr)
            nn = np.argsort(dists)[: self.k]   # nearest first
            preds[j] = _knn_vote(self._ref_labels[nn])
        return preds


# --------------------------------------------------------------------------- #
# Data + race
# --------------------------------------------------------------------------- #

def build_set(classes, frames_per_class, snr_range, seed):
    """Return (frames, labels, snrs) of synthetic IQ from sdrkit.mod."""
    rng = np.random.default_rng(seed)
    frames, labels, snrs = [], [], []
    for li, c in enumerate(classes):
        for _ in range(frames_per_class):
            snr = float(rng.uniform(*snr_range))
            frames.append(make_frame(c, snr, rng))
            labels.append(li)
            snrs.append(snr)
    return frames, np.array(labels), np.array(snrs)


def _accuracy_vs_snr(y_true, y_pred, snrs):
    from ml.eval import accuracy_vs_snr
    return accuracy_vs_snr(y_true, y_pred, snrs)


def _cnn_predict(checkpoint, frames, device="cpu"):
    """Run a trained CNN over the same complex frames; returns predictions."""
    import torch
    from ml.datasets import ArrayIQDataset
    from ml.eval import evaluate

    classes = torch.load(checkpoint, map_location="cpu", weights_only=False)["classes"]
    iq = np.stack([np.stack([f.real, f.imag]) for f in frames]).astype(np.float32)
    ds = ArrayIQDataset(iq, np.zeros(len(frames), dtype=np.int64))
    preds, _ = evaluate(checkpoint, ds, classes, device=device)
    return preds, classes


def race(args) -> dict:
    classes = args.classes.split(",") if args.classes else list(SYNTH_CLASSES)
    snr_range = (args.snr_min, args.snr_max)

    ref_frames, ref_labels, _ = build_set(
        classes, args.ref_per_class, snr_range, seed=args.seed)
    test_frames, test_labels, test_snrs = build_set(
        classes, args.test_per_class, snr_range, seed=args.seed + 1)

    clf = NCDClassifier(k=args.k, compressor=args.compressor).fit(ref_frames, ref_labels)
    ncd_pred = clf.predict(test_frames)
    ncd_acc = float(np.mean(ncd_pred == test_labels))
    ncd_bins, ncd_curve = _accuracy_vs_snr(test_labels, ncd_pred, test_snrs)

    result = {"classes": classes, "ncd_acc": ncd_acc,
              "snr_bins": ncd_bins, "ncd_curve": ncd_curve}

    if args.cnn_checkpoint:
        cnn_pred, cnn_classes = _cnn_predict(args.cnn_checkpoint, test_frames)
        # The CNN returns indices in *its* class order; the test labels are in
        # the requested `classes` order. Remap through the class names so a
        # subset / reordered `--classes` is scored correctly (a CNN prediction
        # for a class not in the local set maps to -1 and counts as wrong).
        cnn_pred = remap_predictions(cnn_pred, cnn_classes, classes)
        cnn_acc = float(np.mean(cnn_pred == test_labels))
        _, cnn_curve = _accuracy_vs_snr(test_labels, cnn_pred, test_snrs)
        result.update({"cnn_acc": cnn_acc, "cnn_curve": cnn_curve})

    return result


def remap_predictions(pred, from_classes, to_classes) -> np.ndarray:
    """Translate label indices from one class ordering to another by name.

    Indices whose class name is absent from ``to_classes`` map to -1, so they
    never match a valid label (correctly counted as errors).
    """
    to_index = {name: i for i, name in enumerate(to_classes)}
    return np.array([to_index.get(from_classes[p], -1) for p in pred])


def save_race_figure(result, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(result["snr_bins"], result["ncd_curve"], "o-",
            label=f"NCD k-NN ({result['ncd_acc']:.2f})")
    if "cnn_curve" in result:
        ax.plot(result["snr_bins"], result["cnn_curve"], "s-",
                label=f"CNN ({result['cnn_acc']:.2f})")
    n = len(result["classes"])
    ax.axhline(1.0 / n, ls="--", color="gray", alpha=0.6, label=f"chance (1/{n})")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1); ax.grid(True, alpha=0.3); ax.legend()
    ax.set_title("Compression (NCD) vs learned CNN")
    fig.tight_layout()
    path = os.path.join(out_dir, "ncd_vs_cnn.png")
    fig.savefig(path, dpi=120); plt.close(fig)
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ml.ncd_baseline",
                                description="Race an NCD k-NN classifier against the CNN.")
    p.add_argument("--classes", default=None, help="comma-separated class subset")
    p.add_argument("--ref-per-class", type=int, default=40)
    p.add_argument("--test-per-class", type=int, default=30)
    p.add_argument("--snr-min", type=float, default=-6.0)
    p.add_argument("--snr-max", type=float, default=18.0)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--compressor", default="zlib", choices=["zlib", "bz2", "lzma"])
    p.add_argument("--cnn-checkpoint", default=None, help="optional CNN .pt to race")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--no-plot", action="store_true",
                   help="skip the figure (the NCD baseline needs no plotting deps)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    result = race(args)
    print(f"NCD k-NN overall accuracy: {result['ncd_acc']:.3f}")
    if "cnn_acc" in result:
        print(f"CNN overall accuracy:      {result['cnn_acc']:.3f}")
    # The NCD baseline is torch- and matplotlib-free; only attempt the figure if
    # asked, and degrade gracefully if matplotlib isn't installed (lean install).
    if not args.no_plot:
        try:
            path = save_race_figure(result, args.out_dir)
            print(f"race figure -> {path}")
        except ImportError:
            print("(matplotlib not installed; skipping figure -- "
                  "pip install matplotlib, or pass --no-plot to silence this.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
