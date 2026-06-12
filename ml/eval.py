"""Evaluate the modulation classifier (Stage 5).

Loads a checkpoint, runs it over a held-out set, and produces the two figures
the acceptance criterion asks for: a confusion matrix and an accuracy-vs-SNR
curve. Works on synthetic data (default) or RadioML.

    python -m ml.eval --checkpoint runs/synth.pt --out-dir runs/
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def _confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def evaluate(checkpoint: str, dataset, classes, device="cpu", batch=256):
    """Return predictions, truths and SNRs over the dataset."""
    import torch
    from torch.utils.data import DataLoader
    from ml.model import build_model

    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_model(len(classes)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    loader = DataLoader(dataset, batch_size=batch)
    preds, truths = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(device)).argmax(1).cpu().numpy())
            truths.append(np.asarray(y))
    return np.concatenate(preds), np.concatenate(truths)


def accuracy_vs_snr(y_true, y_pred, snrs):
    """Per-SNR accuracy as ``(sorted_snrs, accuracies)``."""
    snrs = np.asarray(snrs)
    bins = np.unique(np.round(snrs).astype(int))
    accs = []
    for s in bins:
        mask = np.round(snrs).astype(int) == s
        accs.append(float(np.mean(y_pred[mask] == y_true[mask])) if mask.any() else np.nan)
    return bins, np.array(accs)


def save_figures(cm, classes, snr_bins, snr_acc, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    # Confusion matrix (row-normalized).
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cmn, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Confusion matrix (row-normalized)")
    fig.colorbar(im); fig.tight_layout()
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=120); plt.close(fig)

    # Accuracy vs SNR.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(snr_bins, snr_acc, "o-")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1); ax.grid(True, alpha=0.3)
    ax.set_title("Classification accuracy vs SNR")
    fig.tight_layout()
    snr_path = os.path.join(out_dir, "accuracy_vs_snr.png")
    fig.savefig(snr_path, dpi=120); plt.close(fig)
    return cm_path, snr_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ml.eval", description="Evaluate the modulation classifier.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", choices=["synthetic", "radioml"], default="synthetic")
    p.add_argument("--data", default=None)
    p.add_argument("--frames-per-class", type=int, default=400)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out-dir", default="runs")
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args(argv)

    import torch
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]

    if args.dataset == "synthetic":
        from ml.datasets import SyntheticModulationDataset
        ds = SyntheticModulationDataset(classes=classes,
                                        frames_per_class=args.frames_per_class,
                                        seed=args.seed)
        snrs = ds.snrs()
    else:
        from ml.datasets import ArrayIQDataset, load_radioml
        from ml.train import _split
        frames, labels, snrs, classes = load_radioml(args.data)
        # train.py trained on a split of this very file, so evaluating all of
        # it would score the model mostly on its own training frames. Rebuild
        # the held-out indices from the split metadata in the checkpoint.
        split = ckpt.get("split")
        if split is None:
            raise SystemExit(
                "checkpoint has no train/val split metadata; evaluating this "
                "RadioML file would include the frames the model was trained "
                "on. Re-train with the current ml.train to record the split.")
        _, val_idx = _split(len(frames), split["val_frac"], split["seed"])
        frames, labels, snrs = frames[val_idx], labels[val_idx], snrs[val_idx]
        ds = ArrayIQDataset(frames, labels, snrs)

    y_pred, y_true = evaluate(args.checkpoint, ds, classes, device=args.device)
    cm = _confusion_matrix(y_true, y_pred, len(classes))
    overall = float(np.mean(y_pred == y_true))
    snr_bins, snr_acc = accuracy_vs_snr(y_true, y_pred, snrs)

    cm_path, snr_path = save_figures(cm, classes, snr_bins, snr_acc, args.out_dir)
    print(f"overall accuracy: {overall:.3f}")
    print(f"confusion matrix -> {cm_path}")
    print(f"accuracy vs SNR  -> {snr_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
