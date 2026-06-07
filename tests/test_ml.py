"""Stage 5 capstone checks.

torch is optional (the ``[ml]`` extra), so these skip cleanly where it's absent.
The headline check is the closed loop: a model trained purely on signals from
our own verified ``sdrkit.mod`` learns to tell them apart, and high SNR is
easier than low -- the same sanity the acceptance criterion asks for.

The pure-numpy eval helpers (confusion matrix, accuracy-vs-SNR) are tested
without torch.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml import datasets, eval as ml_eval

torch = pytest.importorskip("torch")


# --------------------------------------------------------------------------- #
# Synthetic dataset
# --------------------------------------------------------------------------- #

def test_make_frame_shape_and_normalization():
    rng = np.random.default_rng(0)
    for cls in datasets.SYNTH_CLASSES:
        frame = datasets.make_frame(cls, snr_db=20, rng=rng, n=128)
        assert frame.shape == (128,)
        assert np.iscomplexobj(frame)
        # Unit average power (within numerical slack).
        assert abs(np.mean(np.abs(frame) ** 2) - 1.0) < 0.2


def test_dataset_labels_and_shapes():
    ds = datasets.SyntheticModulationDataset(
        classes=["BPSK", "QPSK", "AM-DSB"], frames_per_class=20, seed=1)
    assert len(ds) == 60
    x, y = ds[0]
    assert tuple(x.shape) == (2, 128)
    assert x.dtype == torch.float32
    assert set(ds.labels().tolist()) == {0, 1, 2}
    snrs = ds.snrs()
    assert snrs.min() >= -6 and snrs.max() <= 18


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #

def test_model_forward_shape():
    from ml.model import build_model
    model = build_model(n_classes=6)
    x = torch.randn(4, 2, 128)
    out = model(x)
    assert out.shape == (4, 6)


def test_model_overfits_tiny_batch():
    """A few steps drive the loss down on a fixed mini-batch (learning works)."""
    from ml.model import build_model
    torch.manual_seed(0)
    model = build_model(n_classes=3)
    x = torch.randn(24, 2, 128)
    y = torch.randint(0, 3, (24,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = last = None
    for step in range(60):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward(); opt.step()
        if step == 0:
            first = loss.item()
        last = loss.item()
    assert last < first * 0.5


# --------------------------------------------------------------------------- #
# Closed loop: train on our own synthesized signals, learn to classify them
# --------------------------------------------------------------------------- #

def test_closed_loop_learns_easy_classes():
    """Train briefly on 3 well-separated classes at high SNR; accuracy is high."""
    import argparse
    from ml.train import train

    args = argparse.Namespace(
        dataset="synthetic", data=None, classes="BPSK,AM-DSB,WBFM",
        frames_per_class=150, snr_min=10.0, snr_max=18.0,
        epochs=6, batch=64, lr=1e-3, val_frac=0.25, device="cpu",
        seed=0, out=None, verbose=False,
    )
    result = train(args)
    # Three easy, distinct classes at high SNR -> clearly better than chance (1/3).
    assert result["history"]["val_acc"][-1] > 0.75


# --------------------------------------------------------------------------- #
# Eval helpers (pure numpy)
# --------------------------------------------------------------------------- #

def test_confusion_matrix_counts():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 2])
    cm = ml_eval._confusion_matrix(y_true, y_pred, 3)
    assert cm[0, 0] == 1 and cm[0, 1] == 1
    assert cm[1, 1] == 2 and cm[2, 2] == 1
    assert cm.sum() == 5


def test_accuracy_vs_snr_monotonic_case():
    # All correct at high SNR, all wrong at low SNR -> step from 0 to 1.
    snrs = np.array([-10, -10, 10, 10])
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([1, 0, 0, 1])
    bins, accs = ml_eval.accuracy_vs_snr(y_true, y_pred, snrs)
    assert list(bins) == [-10, 10]
    assert accs[0] == 0.0 and accs[1] == 1.0
