"""Train the modulation classifier (Stage 5).

Trains ``ml.model.ModulationCNN`` on either synthetic IQ from sdrkit.mod (the
default, no download needed) or the DeepSig RadioML 2016.10a dataset. Saves a
checkpoint with the class list so eval.py can reload it.

Examples::

    # Synthetic closed loop (works anywhere, CPU or GPU):
    python -m ml.train --epochs 30 --out runs/synth.pt

    # RadioML on the GPU box:
    python -m ml.train --dataset radioml --data RML2016.10a_dict.pkl \
        --epochs 50 --device cuda --out runs/radioml.pt
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def _make_synthetic(args):
    from ml.datasets import SyntheticModulationDataset, SYNTH_CLASSES
    classes = args.classes.split(",") if args.classes else SYNTH_CLASSES
    ds = SyntheticModulationDataset(
        classes=classes, frames_per_class=args.frames_per_class,
        snr_range=(args.snr_min, args.snr_max), seed=args.seed)
    return ds, ds.classes


def _split(n, val_frac, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_val = int(n * val_frac)
    return idx[n_val:], idx[:n_val]


def train(args) -> dict:
    import torch
    from torch.utils.data import DataLoader, Subset
    from ml.model import build_model

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    if args.dataset == "synthetic":
        ds, classes = _make_synthetic(args)
    else:
        from ml.datasets import ArrayIQDataset, load_radioml
        frames, labels, snrs, classes = load_radioml(args.data)
        ds = ArrayIQDataset(frames, labels, snrs)

    train_idx, val_idx = _split(len(ds), args.val_frac, args.seed)
    train_loader = DataLoader(Subset(ds, train_idx), batch_size=args.batch,
                              shuffle=True)
    val_loader = DataLoader(Subset(ds, val_idx), batch_size=args.batch)

    model = build_model(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_acc": []}
    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        train_loss = running / len(train_idx)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
        val_acc = correct / max(total, 1)
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        if args.verbose:
            print(f"epoch {epoch + 1:3d}/{args.epochs}  "
                  f"loss={train_loss:.4f}  val_acc={val_acc:.3f}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        import torch as _t
        # The split metadata lets eval.py reconstruct the held-out indices for
        # a RadioML file, so it never scores the model on its own training set.
        _t.save({"state_dict": model.state_dict(), "classes": classes,
                 "history": history, "dataset": args.dataset,
                 "split": {"seed": args.seed, "val_frac": args.val_frac}},
                args.out)
        if args.verbose:
            print(f"saved checkpoint to {args.out}")
    return {"model": model, "classes": classes, "history": history}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="ml.train", description="Train the modulation classifier.")
    p.add_argument("--dataset", choices=["synthetic", "radioml"], default="synthetic")
    p.add_argument("--data", default=None, help="RadioML pickle path (for --dataset radioml)")
    p.add_argument("--classes", default=None, help="comma-separated synthetic class subset")
    p.add_argument("--frames-per-class", type=int, default=800)
    p.add_argument("--snr-min", type=float, default=-6.0)
    p.add_argument("--snr-max", type=float, default=18.0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/model.pt")
    p.add_argument("--quiet", dest="verbose", action="store_false")
    args = p.parse_args(argv)
    result = train(args)
    print(f"final val_acc = {result['history']['val_acc'][-1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
